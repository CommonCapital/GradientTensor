"""Fresh rollout groups for every update (one unless gradients are accumulated), using TRL's group-relative loss.

Checkpoints use TRL's own format (adapter, optimizer, scheduler, RNG and trainer state) and are sealed
with a GradientTensor manifest once TRL has finished writing them. Resume goes through TRL's
resume_from_checkpoint after the parent checkpoint has been verified.
"""
import json
import math
from pathlib import Path
from .rewards import score
from . import checkpoints
from .models import render
from .evaluation import PROGRESS_EVERY
from .store import event


def gpus(available,group,source=None):
    """GPUs to train on. The trainer would use every visible one and give each its own prompt group, so a
    machine with two GPUs (Kaggle's T4 option) would quietly train on two groups per update.

    Checkpoints written while it did that continue the same way: another number of groups would change
    the prompt order and the updates.
    """
    saved=1
    if source:
        size=json.loads((Path(source)/'trainer_state.json').read_text()).get('train_batch_size') or group
        saved=size//group
    if saved>1 and saved!=available:
        raise ValueError(f'This checkpoint was trained with {saved} GPUs and can only continue with {saved}. Start the run again to use one.')
    return min(available,saved)


def optimize(model,tok,spec,rows,folder,db,job,signature,source=None,track=None,recompute=False,clock=None):
    """recompute: run each layer again for its gradient instead of storing activations. Same result, less memory."""
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from . import speed

    cfg=spec.reward
    clock=clock or speed.Clock()
    fast=spec.precision=='fast'
    # The run's resolved device, not whatever the host offers: CPU may be selected on a CUDA machine.
    device=signature['device']
    if tok.pad_token is None:
        tok.pad_token=tok.eos_token
    tok.padding_side='left'
    dataset=Dataset.from_list([dict(prompt=render(tok,spec.model,'grpo',r.prompt,r.history),reference=r.completion) for r in rows])

    groups=[]

    def verifier(completions,reference,**kwargs):
        parts=[score(cfg,r,c) for r,c in zip(reference,completions,strict=True)]
        rewards=[x['total'] for x in parts]
        groups.append(dict(reward=sum(rewards)/len(rewards),flat=max(rewards)==min(rewards),
              invalid=sum(not x['format'] for x in parts),rollouts=len(parts),
              correctness=sum(x['correctness'] for x in parts)/len(parts)))
        return rewards

    def record():
        """One event per update however many groups it used: a report holds at most 3,000 events."""
        n=len(groups)
        if n:
            event(db,job,reward=sum(g['reward'] for g in groups)/n,flat=all(g['flat'] for g in groups),
                  invalid=sum(g['invalid'] for g in groups),rollouts=sum(g['rollouts'] for g in groups),
                  correctness=sum(g['correctness'] for g in groups)/n)
            groups.clear()

    class Monitor(TrainerCallback):
        def on_pre_optimizer_step(self,args,state,control,**kwargs):
            if fast:
                speed.finite([p for p in model.parameters() if p.requires_grad])

        def on_train_begin(self,args,state,control,**kwargs):
            # After TRL has loaded the checkpoint adapter, so a resumed run starts from restored weights.
            if track:
                track(state.global_step)

        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs and 'loss' in logs:
                if not math.isfinite(logs['loss']):
                    raise ArithmeticError('Nonfinite GRPO loss')
                event(db,job,step=state.global_step,**{k:v for k,v in logs.items()
                      if k!='step' and isinstance(v,(float,int)) and math.isfinite(v)})

        def on_step_end(self,args,state,control,**kwargs):
            record()
            if db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0]=='cancelling':
                control.should_training_stop=True
                control.should_save=True
            elif track and state.global_step%PROGRESS_EVERY==0 and state.global_step<state.max_steps:
                track(state.global_step)
            if state.global_step>=state.max_steps:
                control.should_save=True
            return control

        def on_save(self,args,state,control,**kwargs):
            path=Path(args.output_dir)/f'checkpoint-{state.global_step}'
            checkpoints.seal(path,state.global_step,signature,job)
            event(db,job,checkpoint=state.global_step)

    # steps_per_generation=1 generates and scores one prompt group at a time. By default TRL generates every
    # accumulated group in one batch, which needs more memory, mixes the groups and drops leftover prompts.
    args=GRPOConfig(output_dir=str(folder/'grpo'),max_steps=spec.steps,
        per_device_train_batch_size=cfg.group,num_generations=cfg.group,
        gradient_accumulation_steps=spec.accumulation,steps_per_generation=1,max_prompt_length=512-cfg.tokens,
        max_completion_length=cfg.tokens,temperature=cfg.temperature,top_k=0,
        learning_rate=spec.lr,lr_scheduler_type='constant',weight_decay=0.,
        loss_type='grpo',scale_rewards='group',beta=0.,epsilon=.2,num_iterations=1,
        seed=spec.seed,logging_steps=1,report_to='none',save_steps=min(25,spec.steps),
        save_total_limit=2,gradient_checkpointing=False,bf16=False,fp16=False,
        dataloader_pin_memory=device=='cuda',use_cpu=device!='cuda')
    args._n_gpu=gpus(args.n_gpu,cfg.group,source)
    from trl.trainer.utils import RepeatSampler

    class EpochSampler(RepeatSampler):
        """Prompt order for epoch e depends only on (seed, e), so a resumed run replays it exactly.

        TRL's sampler advances one generator across epochs, which a resumed trainer cannot reproduce.
        Epoch 0 keeps TRL's order because it is seeded with the run seed itself.
        """
        def set_epoch(self,epoch):
            if self.shuffle:
                self.generator.manual_seed(self.seed+epoch)

    class Trainer(GRPOTrainer):
        def _get_train_sampler(self,dataset=None):
            base=super()._get_train_sampler(dataset)
            return EpochSampler(data_source=base.data_source,mini_repeat_count=base.mini_repeat_count,
                batch_size=base.batch_size,repeat_count=base.repeat_count,shuffle=base.shuffle,seed=base.seed)

        def _generate(self,*args,**kwargs):
            with clock('writing'):
                return super()._generate(*args,**kwargs)

        def _calculate_rewards(self,*args,**kwargs):
            with clock('rewards'):
                return super()._calculate_rewards(*args,**kwargs)

        def _save_checkpoint(self,*args,**kwargs):
            with clock('saving'):
                return super()._save_checkpoint(*args,**kwargs)

        def training_step(self,*args,**kwargs):
            loss=super().training_step(*args,**kwargs)
            return loss/speed.SCALE if fast else loss

        def compute_loss(self,model,*args,**kwargs):
            loss=self.stored_or_recomputed(model,*args,**kwargs)
            return loss*speed.SCALE if fast else loss

        def stored_or_recomputed(self,model,*args,**kwargs):
            if not recompute:
                return super().compute_loss(model,*args,**kwargs)
            # Only around the loss: TRL switches its own setting off for generation and back on with other
            # options, under which a frozen base can pass no gradient to the adapter.
            net=self.accelerator.unwrap_model(model)
            net.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
            try:
                return super().compute_loss(model,*args,**kwargs)
            finally:
                net.gradient_checkpointing_disable()

    trainer=Trainer(model=model,args=args,train_dataset=dataset,
                        processing_class=tok,reward_funcs=verifier,callbacks=[Monitor()])
    if trainer.args.world_size!=1:
        raise ValueError('Use one process for GRPO')
    with clock('learning'):
        trainer.train(resume_from_checkpoint=str(source) if source else None)
    return db.execute('SELECT status FROM jobs WHERE id=?',(job,)).fetchone()[0]!='cancelling'
