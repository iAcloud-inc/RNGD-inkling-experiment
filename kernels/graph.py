from pathlib import Path
import sys,os,time,json,hashlib,traceback
import furiosa.torch as ft,furiosa.tcl as tcl
from furiosa.torch.config import CompilerConfig,TacticHintConfig,TacticSortingPolicy,cache_context
from furiosa.tcl.kernel import specialize_kernel
from furiosa.torch._module.kernel import _parse_tcl
from accel import config
ft.set_fusion(8)
root=Path("build/kernels")
def compile(name,fn,dims,constants,policy='fast'):
    dest=root/'work'/name
    dest.mkdir(exist_ok=True)
    path=root/'bin'/(name+'.runnable')
    g=_parse_tcl(specialize_kernel(fn,dims,constexpr=constants))
    print(name,len(g.input_dram_shapes),len(g.output_dram_shapes),g.mutated_input_indices,flush=True)
    if policy=='fast':cfg=config()
    elif policy=='std':cfg=CompilerConfig()
    elif policy.startswith('tune'):
        style=policy[4:]
        opts={
            'lead':dict(dma_grace_period=220000, sync_grace_period_per_chip=100000),
            'lead2':dict(dma_grace_period=80000, dma_throughput_per_pe=100,estimate_dma_command_gather_with_concrete_samples=True),
            'strict':dict(dma_grace_period=500, sync_grace_period_per_chip=500),
            'inter':dict(no_interleaving_at_fusion_stage=True,dma_grace_period=180000),
            'align':dict(use_lowered_repartition_inst_for_aligned_repartition2=True, dma_grace_period=140000),
            'ctrl':dict(scheduler_prioritize_interchip_dependencies=True, dma_grace_period=160000, operator_schedule_heuristics=['SethiUllman']),
            'dfs':dict(dma_grace_period=300000, operator_schedule_heuristics=['DfsPostOrder']),
            'dma':dict(dma_grace_period=140000, dma_throughput_per_pe=144),
            'group':dict(dma_grace_period=240000,coalesce_tensors_by_common_split=True),
            've':dict(dma_grace_period=180000,use_einsum_by_dpe_for_interleaved_mul=True,enable_einsum_fusion=True),
            'core':dict(dma_grace_period=160000,enable_auto_pipeline=False,estimate_dma_command_gather_with_concrete_samples=True),
            'pipe':dict(dma_grace_period=120000,enable_auto_loop_plan=True),
            'size':dict(dma_grace_period=120000,max_operation_memory_ratio=0.65),
            'front':dict(dma_grace_period=180000,allow_unlimited_padding=False,enable_einsum_ml_ordering=False),
            'belt':dict(dma_grace_period=120000, sync_grace_period_per_chip=100000, separate_vector_ops_from_dpe=True),
            'fused':dict(dma_grace_period=45000, enable_einsum_fusion=True,enable_einsum_ml_ordering=False),
            'queue':dict(dma_grace_period=150000, dma_throughput_per_pe=82,scheduler_prioritize_interchip_dependencies=True),
            'rich':dict(dma_grace_period=120000,estimate_dma_command_gather_with_concrete_samples=True,profile_exact_command_cycle=True)
        }[style]
        cfg=CompilerConfig(extra_config=opts,expected_total_beam_states=int(os.getenv("TUNE_STATES","32000")))
    elif policy in ('ahead','sched','early','spare','serial','guard','compact','overlap','relaxed','weights','pack'):
        extra={
           'ahead':dict(dma_grace_period=100000,sync_grace_period_per_chip=100000),
           'sched':dict(dma_grace_period=0,sync_grace_period_per_chip=0),
           'early':dict(dma_grace_period=500000,dma_throughput_per_pe=120,estimate_dma_command_gather_with_concrete_samples=True),
           'spare':dict(dma_grace_period=100000,dma_throughput_per_pe=96),
           'serial':dict(dma_grace_period=200000,operator_schedule_heuristics=['DfsPostOrder']),
           'guard':dict(dma_grace_period=200000,operator_schedule_heuristics=['SethiUllman']),
           'compact':dict(separate_vector_ops_from_dpe=True,dma_grace_period=50000,separate_vrf_from_interleaving=False),
           'overlap':dict(insert_wait_by_estimation=False,dma_grace_period=60000),
           'relaxed':dict(separate_vrf_from_interleaving=False,enable_auto_loop_plan=True),
           'weights':dict(dma_preference=4.0,dma_grace_period=100000,estimate_dma_command_gather_with_concrete_samples=True),
           'pack':dict(dma_preference=0.1,dma_grace_period=200000,dma_throughput_per_pe=128)
        }[policy]
        cfg=CompilerConfig(implicit_type_casting=False,expected_total_beam_states=6000,
              hierarchical_tactic_population=True,local_population_threshold=6,max_num_unique_shapes=5,
              scheduler_beam_search=True,extra_config=extra)
    elif policy=='slim':cfg=CompilerConfig(implicit_type_casting=False,scheduler_beam_search=True,hierarchical_tactic_population=True,expected_total_beam_states=2400,local_population_threshold=6,max_num_unique_shapes=4)
    elif policy=='beam':cfg=CompilerConfig(implicit_type_casting=False,scheduler_beam_search=True,hierarchical_tactic_population=False,expected_total_beam_states=1280,local_population_threshold=2,max_num_unique_shapes=2)
    elif policy in ('io','wide','balanced','donly','deep','free','arithmetic','nogroup','broadio'):
        hint=dict(io=TacticHintConfig.ForLlmModelIOBound,balanced=TacticHintConfig.ForLlmModelComputeIOBalanced,
                  free=TacticHintConfig.NoConstraint,arithmetic=TacticHintConfig.ForLlmModelComputeBound,
                  broadio=TacticHintConfig.ForLlmModelIOBound).get(policy,TacticHintConfig.Default)
        opts=dict(implicit_type_casting=False,tactic_hint=hint,expected_total_beam_states=5000,local_population_threshold=7,
                  max_num_unique_shapes=6,hierarchical_tactic_population=True,scheduler_beam_search=True)
        if policy=='wide':opts.update(max_num_unique_shapes=10,local_population_threshold=10)
        if policy=='donly':opts.update(use_dma_bridges_only=True)
        if policy in ('broadio','free'):opts.update(enable_tactic_pruning=False)
        if policy=='nogroup':opts.update(hierarchical_tactic_population=False)
        if policy=='deep':opts.update(expected_total_beam_states=26000)
        cfg=CompilerConfig(**opts)
    else:raise ValueError(policy)
    start=time.monotonic()
    with cache_context(root_dir=str((dest/'cache').resolve()),summary=True):
        img=g.compile(cfg,task_name=name)
        data=img.serialize()
        tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
        tmp.write_bytes(data)
        tmp.replace(path)
        print('compiled',name,time.monotonic()-start,len(data),flush=True)
def ga(name):
    import splitg
    mode,ss,bb,ww,pol=name.split('_')
    step,bulk,w=map(int,(ss,bb,ww))
    dims=dict(H=8,G=3,D=128,T=1,C=131072//step,KVType=tcl.f8_e4,P=step//256,N=2177,A=256)
    if mode=='hot':dims.update(R=16,E=1024+w,W=w)
    compile(name,getattr(splitg,mode),dims,dict(step=step,bulk=bulk,ratio=bulk//step),pol)
if __name__=='__main__':
    for name in sys.argv[1:]:
        try:ga(name)
        except Exception:traceback.print_exc()
