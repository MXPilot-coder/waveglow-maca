"""Independent device and functional checks on four fixed inputs."""
import os,sys,json,random,runpy,hashlib
from pathlib import Path as P
import torch
assert os.getuid()!=0 and sys.prefix!=sys.base_prefix and sys.prefix==os.environ['MXP_VENV']
assert torch.cuda.is_available() and torch.cuda.device_count()==1 and 'C550' in torch.cuda.get_device_name()
assert str(torch.__version__)=='2.10.0+metax3.10.2.6'
def info(key,**data):print('AUDIT '+json.dumps(dict(kind=key,**data),ensure_ascii=False),flush=True)
def check(y,ref):
    assert isinstance(y,torch.Tensor) and isinstance(ref,torch.Tensor)
    assert y.device.type=='cuda' and y.device.index==0 and ref.device.type=='cpu'
    assert y.shape==ref.shape and 0<y.numel()<=4194304
    a,b=y.detach().to('cpu',dtype=torch.float64),ref.detach().double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    err=(a-b).abs()
    over=int((err>(1e-4+1e-3*b.abs())).sum().item())
    torch.testing.assert_close(a,b,rtol=0.001,atol=0.0001)
    assert not over
    return dict(shape=list(a.shape),count=a.numel(),max_abs=err.max().item(),over=over,
                unequal=int((a!=b).sum().item()),ref=hashlib.sha256(b.contiguous().numpy().tobytes()).hexdigest(),
                output=hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest())
def reject(a,b):
    try:check(a,b)
    except AssertionError:return True
    raise AssertionError("negative control accepted")
root=P('src').resolve()
sys.path.insert(0,str(root))
info("device",name=torch.cuda.get_device_name(),idx=torch.cuda.current_device(),pid=os.getpid(),
     torch=str(torch.__version__),uid=os.getuid(),venv=sys.prefix)
spec=runpy.run_path("case.py")
for n in [1903,7107,int(os.environ['PROBE_SEED']),int(os.environ['PROBE_SEED'])+71]:
    torch.manual_seed(n)
    random.seed(n)
    info('start',seed=n)
    ref=spec['reference'](n)
    assert ref.device.type=='cpu'
    ref=ref.detach().clone()
    y=spec['candidate'](n)
    torch.cuda.synchronize()
    d=check(y,ref)
    wrong=y.detach().double().clone().contiguous()
    wrong.view(-1)[0]=ref.reshape(-1)[0].double().item()+abs(ref.reshape(-1)[0].double().item())+10
    cpu=reject(y.detach().cpu(),ref)
    bad=reject(wrong,ref)
    shape=reject(y.flatten().reshape(1,1,1,1,-1) if y.ndim!=5 else y.flatten(),ref)
    info('check',seed=n,device=str(y.device),negative=[cpu,bad,shape],**d)
    del ref,y,wrong
mods=sorted({str(P(m.__file__).resolve().relative_to(root)) for m in list(sys.modules.values())
    if getattr(m,"__file__",None) and P(m.__file__).resolve().is_relative_to(root)})
assert mods
info("done",modules=mods,peak_memory=torch.cuda.max_memory_allocated())
print('ACCEPTANCE_CHECKS_OK',flush=True)
