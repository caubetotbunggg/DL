import torch
from torch import nn

class LN2d(nn.Module):
    def __init__(self,c):
        super().__init__(); self.ln=nn.LayerNorm(c)
    def forward(self,x): return self.ln(x.permute(0,2,3,1)).permute(0,3,1,2)
class SimpleGate(nn.Module):
    def forward(self,x):
        a,b=x.chunk(2,dim=1); return a*b
class LocalBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.local=nn.Sequential(LN2d(c),nn.Conv2d(c,2*c,1),nn.Conv2d(2*c,2*c,3,padding=1,groups=2*c),SimpleGate(),nn.Conv2d(c,c,1))
        self.ffn=nn.Sequential(LN2d(c),nn.Conv2d(c,2*c,1),SimpleGate(),nn.Conv2d(c,c,1))
        self.beta=nn.Parameter(torch.zeros(1,c,1,1)); self.gamma=nn.Parameter(torch.zeros(1,c,1,1))
    def forward(self,x):
        y=x+self.beta*self.local(x); return y+self.gamma*self.ffn(y)
def pos2d(h,w,d):
    assert d%4==0
    yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij'); freq=10000**(-torch.arange(d//4).float()/(d//4))
    y=yy.reshape(-1,1)*freq; x=xx.reshape(-1,1)*freq
    return torch.cat([y.sin(),y.cos(),x.sin(),x.cos()],-1).unsqueeze(0)
class V0(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=nn.Sequential(nn.PixelUnshuffle(8),nn.Conv2d(192,96,3,padding=1))
        self.stages=nn.Sequential(*[LocalBlock(96) for _ in range(2)],nn.Conv2d(96,128,2,2),*[LocalBlock(128) for _ in range(2)],nn.Conv2d(128,192,2,2),*[LocalBlock(192) for _ in range(2)])
        self.spatial_proj=nn.Linear(192,256); self.register_buffer('pe',pos2d(16,16,256))
        self.queries=nn.Parameter(torch.empty(1,64,256)); nn.init.trunc_normal_(self.queries,std=.02)
        self.qnorm=nn.LayerNorm(256); self.fnorm=nn.LayerNorm(256); self.ca=nn.MultiheadAttention(256,8,batch_first=True)
        self.latent=nn.Sequential(*[nn.TransformerEncoderLayer(256,8,512,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(4)])
        self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,64))
    def forward(self,x):
        assert x.ndim==4 and tuple(x.shape[1:])==(3,512,512),x.shape
        f=self.stages(self.stem(x)).flatten(2).transpose(1,2); f=self.fnorm(self.spatial_proj(f)+self.pe)
        z=self.queries.expand(x.shape[0],-1,-1); z=z+self.ca(self.qnorm(z),f,f,need_weights=False)[0]
        return self.out(self.latent(z)).transpose(1,2).unsqueeze(2).contiguous()
