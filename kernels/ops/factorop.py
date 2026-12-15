from __future__ import annotations

from fastm import tcl,einsum_dpe_typed,typecast,reduce_sum,table_lookup,binary_mul,batch_middle

from speedgate import gateit,fixed_post_mlp

@tcl.kernel
def factora1up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(256)
    Tail=tcl.Axis(R.size.div_exact(256))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora1dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(256)
    Tail=tcl.Axis(R.size.div_exact(256))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora1(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factora1up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factora1dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factora2up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(128)
    Tail=tcl.Axis(R.size.div_exact(128))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora2dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(128)
    Tail=tcl.Axis(R.size.div_exact(128))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora2(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factora2up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factora2dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factora4up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora4dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora4(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factora4up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factora4dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factora8up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora8dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factora8(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factora8up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factora8dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorb1up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(256)
    Tail=tcl.Axis(R.size.div_exact(256))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb1dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(256)
    Tail=tcl.Axis(R.size.div_exact(256))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb1(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorb1up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorb1dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorb2up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(128)
    Tail=tcl.Axis(R.size.div_exact(128))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb2dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(128)
    Tail=tcl.Axis(R.size.div_exact(128))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb2(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorb2up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorb2dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorb4up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb4dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb4(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorb4up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorb4dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorb8up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb8dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Cols],tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorb8(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorb8up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorb8dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorc1up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc1dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc1(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorc1up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorc1dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorc2up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc2dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc2(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorc2up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorc2dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorc4up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(16)
    Tail=tcl.Axis(R.size.div_exact(16))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc4dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(16)
    Tail=tcl.Axis(R.size.div_exact(16))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc4(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorc4up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorc4dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factorc8up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(8)
    Tail=tcl.Axis(R.size.div_exact(8))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc8dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(8)
    Tail=tcl.Axis(R.size.div_exact(8))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Q,Rows,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factorc8(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factorc8up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factorc8dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factord1up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord1dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(64)
    Tail=tcl.Axis(R.size.div_exact(64))
    Cols=tcl.Axis(1)
    Width=tcl.Axis((G.size*B.size).div_exact(1))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord1(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factord1up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factord1dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factord2up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord2dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(32)
    Tail=tcl.Axis(R.size.div_exact(32))
    Cols=tcl.Axis(2)
    Width=tcl.Axis((G.size*B.size).div_exact(2))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord2(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factord2up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factord2dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factord4up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(16)
    Tail=tcl.Axis(R.size.div_exact(16))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord4dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(16)
    Tail=tcl.Axis(R.size.div_exact(16))
    Cols=tcl.Axis(4)
    Width=tcl.Axis((G.size*B.size).div_exact(4))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord4(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factord4up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factord4dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def factord8up(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(8)
    Tail=tcl.Axis(R.size.div_exact(8))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord8dn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(4)
    Chip=tcl.Axis(1)
    Rows=tcl.Axis(8)
    Tail=tcl.Axis(R.size.div_exact(8))
    Cols=tcl.Axis(8)
    Width=tcl.Axis((G.size*B.size).div_exact(8))
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    mat:f8_e4[T,C,Q,Rows,Tail,Cols,Width]=tcl.reshape(sw)
    src:bf16[T,C,Q,Cols,Width]=tcl.reshape(act)
    value:f8_e4[T,C,Q,Cols,Width]=typecast(src,tcl.f8_e4)
    mask=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Slice:[Rows,Q,Cols]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,Rows,Tail]=einsum_dpe_typed(mat,value,[T,C,Q,Rows,Tail],tcl.f32,compiler_hints=mask)
    row:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def factord8(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=factord8up(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=factord8dn(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

