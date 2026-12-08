"""Receiver-only controls. Each model returns an I/Q correction."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from tools import vp_1103_recovp_hybrid as v1
from tools.unet_ablation.models import DoubleConv, PlainUNet


def iq(value):
    return torch.stack((value.real,value.imag),1)


def counts(module):
    return v1.effective_real_parameters(module)


def receive_template():
    time=torch.arange(v1.PULSE_LENGTH,dtype=torch.float64)/60e6-5e-6
    pulse=torch.exp(1j*math.pi*3e12*time.square()) / math.sqrt(v1.PULSE_LENGTH)
    return torch.fft.fft(pulse,n=v1.FFT_LENGTH).cfloat()


def features(x,spectrum):
    mf=torch.fft.ifft(torch.fft.fft(x,n=v1.FFT_LENGTH)*spectrum.conj())[...,:v1.T]
    lag=v1._lag_product(mf)
    values=torch.stack((torch.log1p(mf.abs()),lag.real,lag.imag,(x*mf.conj()).real),1)
    return mf,values


class HybridCorrection(v1.ReCoVPHybrid):
    def forward(self,y):
        out=self.factor(y)
        observed=v1._complex_input(y)
        return iq(observed-out['restored']),iq(observed-out['stage1_restored'])


class HybridStage1(v1.ReCoVPStage1):
    def __init__(self,wide=False):
        super().__init__()
        if wide:
            a,b,c=(19,39,63)
            self.enc0=v1._DoubleConv(4,a)
            self.enc1=v1._DoubleConv(a,b)
            self.enc2=v1._DoubleConv(b,c)
            self.dec1=v1._DoubleConv(c+b,b)
            self.dec0=v1._DoubleConv(b+a,a)
            self.refine_head=nn.Sequential(nn.Linear(a+c+2,64),nn.SiLU(),nn.Linear(64,1))
            self.window_head=nn.Sequential(nn.Conv1d(a+9,12,3,padding=1),nn.SiLU(),nn.Conv1d(12,1,3,padding=1))
            self.shared_precision_head=nn.Sequential(nn.Linear(a+c+4,16),nn.SiLU(),nn.Linear(16,1))
            nn.init.normal_(self.refine_head[-1].weight,std=.005)
            nn.init.zeros_(self.refine_head[-1].bias)
            nn.init.normal_(self.shared_precision_head[-1].weight,std=.01)
            nn.init.constant_(self.shared_precision_head[-1].bias,22.)

    def factor(self,inp):
        return super().forward(inp)

    def forward(self,inp):
        observed=v1._complex_input(inp)
        return iq(observed-self.factor(inp)['restored'])


class PlainTemplate(PlainUNet):
    def __init__(self):
        super().__init__()
        a,b,c=18,41,74
        self.enc0=DoubleConv(6,a)
        self.enc1=DoubleConv(a,b)
        self.enc2=DoubleConv(b,c)
        self.dec1=DoubleConv(c+b,b)
        self.dec0=DoubleConv(b+a,a)
        self.register_buffer('matched',receive_template())

    def forward(self,y):
        scale,x=v1._rms_scale(v1._complex_input(y))
        _,extra=features(x,self.matched)
        f0=self.enc0(torch.cat((iq(x),extra),1))
        f1=self.enc1(F.max_pool1d(f0,2))
        f2=self.enc2(F.max_pool1d(f1,2))
        d1=self.dec1(torch.cat((F.interpolate(f2,size=f1.shape[-1],mode='linear',align_corners=False),f1),1))
        d0=self.dec0(torch.cat((F.interpolate(d1,size=f0.shape[-1],mode='linear',align_corners=False),f0),1))
        return self.out(d0)*scale[:,None]


class DirectRefiner(nn.Module):
    def __init__(self,golden=False):
        super().__init__()
        self.core=v1.EquivComplexUNetRefiner()
        self.golden=golden
        self.register_buffer('matched',receive_template())
        if golden:
            a,b,c,d=13,19,25,29
            core=self.core
            core.stem=v1.EquivComplexGatedBlock(2,a)
            core.enc0=v1._Stage2Level(a,a,residual=True)
            core.enc1=v1._Stage2Level(a,b)
            core.enc2=v1._Stage2Level(b,c)
            core.bottleneck2=v1._Stage2Level(c,d,dilation=1,residual=True)
            core.bottleneck_d2=v1._Stage2Level(d,d,dilation=2,residual=True)
            core.bottleneck_d4=v1._Stage2Level(d,d,dilation=4,residual=True)
            core.dec2=v1._Stage2Level(d+c,c)
            core.dec1=v1._Stage2Level(c+b,b)
            core.dec0=v1._Stage2Level(b+a,a)
            core.out=v1.BiasFreeComplexConv1d(a,1,kernel_size=1)
            for layer in core.modules():
                if isinstance(layer,v1.EquivComplexGatedBlock):
                    gate=layer.gate
                    layer.gate=nn.Conv1d(gate.in_channels+4,gate.out_channels,3,padding=gate.padding,dilation=gate.dilation)
            core.alpha=nn.Sequential(nn.Linear(32,4),nn.SiLU(),nn.Linear(4,1))
            nn.init.constant_(core.alpha[-1].bias,-3.)
            nn.init.normal_(core.out.real.weight,std=1e-3)
            nn.init.normal_(core.out.imag.weight,std=1e-3)

    def forward(self,y):
        z=v1._complex_input(y)
        scale,x=v1._rms_scale(z)
        if not self.golden:
            return iq(self.core(z,torch.zeros_like(z),z,scale,self.matched)['delta'])
        core=self.core
        mf,context=features(x,self.matched)
        unit=torch.ones_like(scale)
        inv=torch.cat((core.invariant_features(x,mf,unit),context),1)
        levels=(inv,F.avg_pool1d(inv,2),F.avg_pool1d(inv,4),F.avg_pool1d(inv,8))
        x0=core.stem(torch.stack((x,mf),1),inv,unit)
        e0=core.enc0(x0,inv,unit)
        e1=core.enc1(v1._complex_pool(e0),levels[1],unit)
        e2=core.enc2(v1._complex_pool(e1),levels[2],unit)
        mid=core.bottleneck2(v1._complex_pool(e2),levels[3],unit)
        mid=core.bottleneck_d2(mid,levels[3],unit)
        mid=core.bottleneck_d4(mid,levels[3],unit)
        def merge(up, skip):
            return torch.cat((v1._complex_interpolate(up,skip.shape[-1]),skip),1)
        d2=core.dec2(merge(mid,e2),levels[2],unit)
        d1=core.dec1(merge(d2,e1),levels[1],unit)
        d0=core.dec0(merge(d1,e0),inv,unit)
        power=mf.abs().square()
        capture=torch.log(power.mean(-1)/(x.abs().square().mean(-1)+1e-12)+1e-6)
        contrast=torch.log(power.amax(-1)/(power.mean(-1)+1e-12)+1e-6)
        alpha=torch.sigmoid(core.alpha(torch.cat((core._stats(inv),capture[:,None],contrast[:,None]),1)))
        return iq(alpha*core.out(d0)[:,0]*scale)


class ComplexResidual(nn.Module):
    def __init__(self,width,dilation=1):
        super().__init__()
        self.first=v1.BiasFreeComplexConv1d(width,width,3,dilation)
        self.second=v1.BiasFreeComplexConv1d(width,width,3,dilation)

    def forward(self,z):
        hidden=self.first(z)
        return z+self.second(hidden*torch.sigmoid(hidden.abs()))


class ComplexFista(nn.Module):
    def __init__(self,steps):
        super().__init__()
        width=49
        self.width=width
        self.steps=steps
        self.analysis=v1.BiasFreeComplexConv1d(1,width)
        self.synthesis=v1.BiasFreeComplexConv1d(width,1)
        self.proximal=nn.Sequential(ComplexResidual(width),ComplexResidual(width,2))
        self.step=nn.Parameter(torch.zeros(steps))

    def forward(self,y):
        scale,x=v1._rms_scale(v1._complex_input(y))
        observed=x[:,None]
        previous=observed.new_zeros(observed.shape[0],self.width,observed.shape[-1])
        momentum=previous
        t=1.
        for i in range(self.steps):
            rate=.1*torch.sigmoid(self.step[i])
            grad=self.analysis(self.synthesis(momentum)-observed)
            current=self.proximal(momentum-rate*grad)
            next_t=(1+math.sqrt(1+4*t*t))/2
            momentum=current+(t-1)/next_t*(current-previous)
            previous,t=current,next_t
        return iq(self.synthesis(previous)[:,0]*scale)


class MultiResidualED(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv1d(2,24,5,padding=2)
        self.down1=nn.Conv1d(24,40,5,stride=2,padding=2)
        self.down2=nn.Conv1d(40,56,5,stride=2,padding=2)
        self.bridge=nn.ModuleList(nn.Conv1d(56,56,3,padding=1) for _ in range(3))
        self.up1=nn.Conv1d(56,40,5,padding=2)
        self.up2=nn.Conv1d(40,24,5,padding=2)
        self.out=nn.Conv1d(24,2,3,padding=1)

    def forward(self,y):
        scale,x=v1._rms_scale(v1._complex_input(y))
        shallow=F.gelu(self.stem(iq(x)))
        middle=F.gelu(self.down1(shallow))
        deep=F.gelu(self.down2(middle))
        for block in self.bridge:
            deep=deep+F.gelu(block(deep))
        middle=middle+self.up1(F.interpolate(deep,size=middle.shape[-1],mode='linear',align_corners=False))
        shallow=shallow+self.up2(F.interpolate(middle,size=shallow.shape[-1],mode='linear',align_corners=False))
        return self.out(shallow)*scale[:,None]


class ComplexAttentionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        width=37
        self.encoder=v1.BiasFreeComplexConv1d(1,width,5)
        self.encode=ComplexResidual(width)
        self.qkv=nn.ModuleList(v1.BiasFreeComplexConv1d(width,width,1) for _ in range(3))
        self.output=v1.BiasFreeComplexConv1d(width,width,1)
        self.decode=nn.Sequential(ComplexResidual(width,2),ComplexResidual(width))
        self.head=v1.BiasFreeComplexConv1d(width,1,3)

    def forward(self,y):
        scale,x=v1._rms_scale(v1._complex_input(y))
        feature=self.encode(self.encoder(x[:,None]))
        tokens=torch.complex(F.avg_pool1d(feature.real,8),F.avg_pool1d(feature.imag,8))
        query,key,value=(layer(tokens).transpose(1,2) for layer in self.qkv)
        affinity=(query@key.mH).real/math.sqrt(query.shape[-1])
        weights=affinity.softmax(-1)
        mixed=torch.complex(weights@value.real,weights@value.imag).transpose(1,2)
        feature=feature+v1._complex_interpolate(self.output(mixed),feature.shape[-1])
        return iq(self.head(self.decode(feature))[:,0]*scale)


def build(name,steps=None):
    options={'hybrid':HybridCorrection,'plain_unet':PlainUNet,'plain_unet_tail':PlainUNet,
             'plain_unet_template':PlainTemplate,'tc_eqcunet':lambda:DirectRefiner(True),
             'stage1_only_29k':HybridStage1,'stage1_only_matched_58k':lambda:HybridStage1(True),
             'refiner_only_29k':DirectRefiner,'cv_fista_matched':lambda:ComplexFista(steps),
             'mred_receiver':MultiResidualED,'cv_attn_unet':ComplexAttentionUNet}
    model=options[name]()
    if name=='tc_eqcunet' and counts(model)>59_700:
        raise ValueError(f'TC-EqCUNet exceeds the effective parameter budget ({counts(model)})')
    return model
