import pytest

from gradienttensor import card, evaluation, models
from gradienttensor.answers import Writer
from gradienttensor.core import Pair
from gradienttensor.rewards import Reward
from test_local import llama


def alone(net,prompt,end,budget,context):
    import torch
    out=net.generate(torch.tensor([prompt]),attention_mask=torch.ones(1,len(prompt),dtype=torch.long),pad_token_id=end,
        eos_token_id=end,max_new_tokens=min(budget,context-len(prompt)),do_sample=False)[0,len(prompt):].tolist()
    return (out[:out.index(end)],False) if end in out else (out,True)


@pytest.mark.parametrize('kind',['gpt2','llama'])
def test_same_answers_as_one_at_a_time(tmp_path,kind):
    """Padding and neighbours must not reach an answer, whatever the prompt lengths."""
    import torch
    torch.manual_seed(3)
    if kind=='gpt2':
        net,tok=models.demo()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path=llama(tmp_path/'m')
        net,tok=AutoModelForCausalLM.from_pretrained(path),AutoTokenizer.from_pretrained(path)
    net.eval()
    context=net.config.max_position_embeddings
    # The end token is made likely enough that some answers finish early and others are cut off.
    head=net.get_output_embeddings()
    bias=torch.zeros(head.weight.shape[0])
    bias[tok.eos_token_id]=.35 if kind=='gpt2' else .2
    head.bias=torch.nn.Parameter(bias)
    sizes=[1,40,3,17,context-5,9,context-1,30,2,25,12,context-24,7]
    prompts=[torch.randint(3,200,(n,)).tolist() for n in sizes]
    writer=Writer('cpu',tok.eos_token_id,24,context,size=4)
    assert sorted(i for g in writer.batches(prompts) for i in g)==list(range(len(prompts)))
    assert max(map(len,writer.batches(prompts)))==4
    found=writer(net,prompts)
    assert found==[alone(net,p,tok.eos_token_id,24,context) for p in prompts]
    assert {cut for _,cut in found}=={True,False}
    assert len(found[4][0])<=5 and len(found[6][0])<=1


def test_smaller_batches_when_memory_runs_out():
    import torch
    seen=[]
    class Net:
        def generate(self,ids,**options):
            seen.append(len(ids))
            if len(ids)>3:
                raise RuntimeError('CUDA out of memory. Tried to allocate')
            return torch.cat([ids,torch.full((len(ids),1),7)],1)
    writer=Writer('cpu',0,4,100,size=8)
    assert writer(Net(),[[5]*(i+1) for i in range(9)])==[([7],True)]*9
    assert seen==[8,4,2,2,2,2,1] and writer.size==2
    class Broken:
        def generate(self,ids,**options):
            raise RuntimeError('shape mismatch')
    with pytest.raises(RuntimeError,match='shape'):
        writer(Broken(),[[1]])
    class Full:
        def generate(self,ids,**options):
            raise RuntimeError('out of memory')
    with pytest.raises(RuntimeError,match='memory'):
        writer(Full(),[[1],[2]])


def report(cut_before,cut_after,right_before=18,right_after=25,budget=256):
    rows=[Pair(prompt=str(i),completion=str(i)) for i in range(40)]
    reward=Reward(template='answer-v1',tokens=max(16,budget))
    side=lambda right,cut:dict(loss=1.,accuracy=right/40,cut=cut,predictions=[f'Answer: {i if i<right else 999}' for i in range(40)])
    a,b=side(right_before,cut_before),side(right_after,cut_after)
    none=dict(validation=0,test=0)
    return dict(job='0'*32,model='demo',steps=5,hardware='x',seconds=1.,reload_verified=True,objective='grpo',reward=reward.model_dump(),
        before=a,after=b,test_before=a,test_after=b,data=dict(budget=budget,leaks=none,unreachable=none),
        comparison=dict(test=evaluation.compare(a['predictions'],b['predictions'],rows,reward)))


def test_cut_off_answers_are_reported():
    seen=report(23,12)
    notes=evaluation.summarize(seen)['warnings']
    assert any('12 of 40 test examples were cut off at 256 tokens' in n for n in notes)
    assert any('fell from 23 to 12' in n for n in notes)
    assert '| Test answers cut off at 256 tokens | 23/40 | 12/40 |' in card.render(seen)
    assert not any('cut' in n.lower() for n in evaluation.summarize(report(1,1))['warnings'])
    # Fewer cut-off answers explain nothing when the score did not rise.
    assert not any('fell from 23' in n for n in evaluation.summarize(report(23,1,right_after=18))['warnings'])
    # One number needs no end token, and older reports have no count.
    for quiet in (report(40,40,budget=1),report(None,None)):
        assert evaluation.cut_off(quiet) is None and 'cut off' not in card.render(quiet)
