import torch
from types import SimpleNamespace
from reference_control import install
from restore import channel_regression,finish, np

def test_masks():
    mask=np.zeros((16,32),bool)
    mask[0,0]=True
    for arm in ['F','C0','C5']:
        class Pass(torch.nn.Module):
            def forward(self,**kw):return kw.get('attention_mask')
        tr=Pass()
        blocks=[SimpleNamespace(attn=Pass()) for _ in range(25)]
        tr.transformer_blocks=blocks[:5]
        tr.single_transformer_blocks=blocks[5:]
        audit=install(SimpleNamespace(transformer=tr),mask,arm)
        for call in range(100):
            tr(img_ids=torch.tensor([[[0,0,0],[0,0,1],[1,0,0],[1,0,1]]]),hidden_states=torch.zeros(1,4),encoder_hidden_states=torch.zeros(1,3))
            for j,b in enumerate(blocks):
                bias=b.attn(hidden_states=torch.zeros(1,4 if j<5 else 7),encoder_hidden_states=torch.zeros(1,3))
                target=arm=='C0' or (arm=='C5' and 5<=j<10 and call<50)
                assert bias.isneginf().flatten().tolist()==[False]*5+[target,False]
        audit()

def test_fallback():
    d=np.full((64,64,3),255,np.uint8)
    core=np.zeros((64,64),bool)
    core[:20]=True
    assert channel_regression(d,core)[1] is None
    assert channel_regression(d,~np.zeros_like(core))[1] is None
    assert 'skipped' in finish(d,d,core,core)[2]

if __name__=='__main__':
    test_masks()
    test_fallback()
    print('PASS')
