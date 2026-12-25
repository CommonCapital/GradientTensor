"""Write greedy answers to held-out prompts, several at a time."""
BATCH = 16


class Writer:
    """Prompts are padded on the left, so every answer starts right after its own prompt.

    Rounding depends slightly on the batch, so an answer can differ from one written alone when two tokens are
    almost equally likely. Every score in a run therefore uses the same writer and the same batches.
    """
    def __init__(self,device,end,budget,context,size=BATCH):
        self.device,self.end,self.budget,self.context,self.size=device,end,budget,context,size

    def batches(self,prompts):
        """Indices in groups of similar length. A prompt with no room for a full answer goes alone, with a lower limit."""
        order=sorted(range(len(prompts)),key=lambda i:(len(prompts[i]),i))
        full=[i for i in order if len(prompts[i])+self.budget<=self.context]
        return [full[i:i+self.size] for i in range(0,len(full),self.size)]+[[i] for i in order if len(prompts[i])+self.budget>self.context]

    def write(self,net,prompts):
        """Token IDs of each answer without its end token, and whether it was cut off at the limit."""
        import torch
        width=max(map(len,prompts))
        room=min(self.budget,self.context-width)
        ids=torch.tensor([[self.end]*(width-len(p))+p for p in prompts],device=self.device)
        mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prompts],device=self.device)
        with torch.no_grad():
            output=net.generate(ids,attention_mask=mask,pad_token_id=self.end,eos_token_id=self.end,
                                max_new_tokens=room,do_sample=False)[:,width:].tolist()
        return [(row[:row.index(self.end)],False) if self.end in row else (row,True) for row in output]

    def __call__(self,net,prompts):
        import torch
        while True:
            found=[None]*len(prompts)
            try:
                for group in self.batches(prompts):
                    for i,answer in zip(group,self.write(net,[prompts[i] for i in group]),strict=True):
                        found[i]=answer
                return found
            except RuntimeError as exc:
                # Scoring must not end a run that had enough memory to train.
                if 'out of memory' not in str(exc).lower() or self.size==1:
                    raise
            self.size//=2
            if self.device=='cuda':
                torch.cuda.empty_cache()
