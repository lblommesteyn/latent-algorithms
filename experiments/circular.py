"""Development follow-up with periodic operand features and a shared decoder."""
from . import pilot
from .pilot import torch,nn,P,Path,cfg

class CircularModel(pilot.Model):
    def __init__(self):
        super().__init__()
        angles = torch.arange(P)*2*torch.pi/P
        self.register_buffer('circle',torch.stack([angles.cos(),angles.sin()],1))
        self.project = nn.Linear(2,64,bias=False)

    def forward(self,tokens,cache=None,edit=None):
        x = torch.cat([self.project(self.circle[tokens[:,:2]]),self.emb(tokens[:,2:])],1)+self.pos
        for i,block in enumerate(self.blocks):
            x = block(x,i,cache,edit)
            x = pilot.intervene(x,f'{i}r',cache,edit)
        return self.read(x[:,-1])

if __name__=='__main__':
    pilot.Model = CircularModel
    cfg.update(prefix='circle-',steps=1200,lr=0.001,weight_decay=0.05)
    for seed in cfg['seeds']:
        for regime in ('mixed','biased','add','lookup','changing'):
            if not Path(f'results/circle-{regime}-{seed}-1200.pt').exists():
                pilot.train(seed,regime)
