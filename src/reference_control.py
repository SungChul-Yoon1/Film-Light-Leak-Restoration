"""Klein Base 4B, 50 steps with two CFG calls per step."""
import numpy as np

def install(pipe, mask, arm):
    import torch
    h,w=mask.shape
    drop=mask.reshape(h//16,16,w//16,16).any(axis=(1,3)).ravel()
    n=len(drop)
    blocks=[*pipe.transformer.transformer_blocks,*pipe.transformer.single_transformer_blocks]
    if len(blocks)!=25 or arm not in ('F','C0','C5'): raise ValueError('unsupported configuration')
    counts=[0]*25
    blocked=[0]*25
    masks={}
    def prepare(mod,args,kw):
        if masks:return
        ids=kw['img_ids'][0]
        text=kw['encoder_hidden_states'].shape[1]
        grid=np.indices((h//16,w//16)).reshape(2,-1).T
        if (len(ids)!=2*n or not (ids[:n,0]==0).all() or not (ids[n:,0]>0).all()
            or not torch.equal(ids[:n,1:3],ids[n:,1:3]) or not np.array_equal(ids[n:,1:3].cpu().numpy(),grid)):
            raise RuntimeError('Unexpected Klein reference layout')
        zero=kw['hidden_states'].new_zeros((1,1,1,text+2*n))
        bias=zero.clone()
        bias[...,text+n+np.flatnonzero(drop)]=-torch.inf
        masks.update({False:zero,True:bias})
    def hook(i):
        def apply(mod,args,kw):
            off=arm=='C0' or (arm=='C5' and 5<=i<10 and counts[i]<50)
            size=kw['hidden_states'].shape[1]+(kw['encoder_hidden_states'].shape[1] if i<5 else 0)
            if kw.get('attention_mask') is not None or size!=masks[off].shape[-1]:
                raise RuntimeError('Unexpected attention mask or sequence length')
            kw['attention_mask']=masks[off]
            counts[i]+=1
            blocked[i]+=int(off)
            return args,kw
        return apply
    handles=[pipe.transformer.register_forward_pre_hook(prepare,with_kwargs=True)]
    handles.extend(b.attn.register_forward_pre_hook(hook(i),with_kwargs=True) for i,b in enumerate(blocks))
    def audit():
        for handle in handles:handle.remove()
        expected={'F':[0]*25,'C0':[100]*25,'C5':[0]*5+[50]*5+[0]*15}
        if counts!=[100]*25 or blocked!=expected[arm]:raise RuntimeError('Unexpected CFG schedule')
        return dict(arm=arm,calls=counts,blocked=blocked,reference_tokens=n,mask_tokens=int(drop.sum()))
    return audit
