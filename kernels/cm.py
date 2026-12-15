from pathlib import Path
import sys,time,fastm
import torch,furiosa.torch as ft
from furiosa.torch.config import CompilerConfig,TacticHintConfig,TacticSortingPolicy,cache_context
from furiosa.tcl.kernel import specialize_kernel
from furiosa.torch._module.kernel import _parse_tcl
ft.set_fusion(8)
name=sys.argv[1]
dest=Path('build/kernels/work')/name;dest.mkdir(exist_ok=True)
mode,n=name.split('_');n=int(n)
cfg=CompilerConfig(implicit_type_casting=False,tactic_hint=TacticHintConfig.ForLlmModelIOBound,tactic_sorting_policy=TacticSortingPolicy.ByEstimation,scheduler_beam_search=False,hierarchical_tactic_population=False,max_num_unique_shapes=2,expected_total_beam_states=8,local_population_threshold=2)
axes=dict(T=n,D=2304,Chunks=3,E=128,U=1024,R=2304,G=144,P=8,L=72,K=8,B=16,F=1152)
if mode in ('store','dense'): del axes['P']
t=time.monotonic()
g=_parse_tcl(specialize_kernel(getattr(fastm,mode+('_slots' if n==1 else '_flat')),axes))
print(name,len(g.input_dram_shapes),len(g.output_dram_shapes),g.mutated_input_indices)
with cache_context(root_dir=str((dest/'cache').resolve()),summary=True):
    img=g.compile(cfg,task_name='moe_'+name)
    print('compiled',time.monotonic()-t,len(img.input_dram_shapes),len(img.output_dram_shapes))
    out=Path('build/kernels/bin')/(name+'.runnable')
    out.with_suffix('.tmp').write_bytes(img.serialize())
    out.with_suffix('.tmp').replace(out)
