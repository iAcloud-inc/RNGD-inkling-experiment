//! One activation stays in the TRF. Fetch packed weights through the
//! main-context LUT, form a scaled FP32 partial every 16 elements and
//! reduce eight scales per vector without a restored weight buffer.
use furiosa_opt_std::prelude::*;
axes![L=2, A=8, E=128, J=8, S=64, G=3, M=12, K=1152, B=72, W=32];
type Chip=m![1];
type C=m![J / 4];
type Sl=m![J % 4,S];
#[device(chip=1)]
pub fn project(
   device: &mut Device,
   act: &HbmTensor<f8e4m3,Chip,m![J,K]>,
   ids: &HbmTensor<i32,Chip,m![J]>,
   packed: &HbmTensor<f8e4m3,Chip,m![E,S,W,M,B]>,
) -> HbmTensor<f32,Chip,m![J,S,G,M]> {
   let idm:DmTensor<i32,Chip,C,m![1 # 256],m![J % 4]>=ids.to_dm(&mut device.tdma);
   let isp:SpmTensor<i32,Chip,C,m![1 # 4],m![J % 4]>=idm.to_spm(&mut device.tdma);
   let a=act.to_dm::<C,Sl,m![K]>(&mut device.tdma);
   let blob:DmTensor<f8e4m3,Chip,C,Sl,m![W,M,B]>=packed.gather::<m![E],m![S,W,M,B]>().by_positions::<m![J]>(&isp).to_dm(&mut device.tdma);
   let mut y=DmTensor::<f32,Chip,C,Sl,m![G,M,1 # 2]>::new();
   let a8=unsafe{a.view().reinterpret::<f8e4m3,m![B / 8,L,B % 8,A]>()};
   let x:TrfTensor<f8e4m3,Chip,C,Sl,m![1],m![B / 8,L,B % 8,A]>=device.sub
       .begin(a8).fetch::<m![B / 8,L,B / 4 % 2],m![B % 4,A]>()
       .collect::<m![B / 8,L,B / 4 % 2],m![B % 4,A]>().to_trf();
   #[unroll]
   for i in 0..G::SIZE {
       // SAFETY: each W unit occupies M*K/16 bytes. The final G units are FP8 scales.
       let bg=unsafe{blob.view().reinterpret::<f8e4m3,m![W,M,B]>()}.tile::<m![W],1,m![1 # 32,M,B]>(24+i);
       // Read 8 successive units as one M-by-K E2M1 matrix for this group.
       let w=unsafe{blob.view().reinterpret::<f4e2m1,m![W,M,K / 8]>()}.tile::<m![W],8,m![W = 8 # 32,M,K / 8]>(8*i);
       let wg=unsafe{w.unpad::<m![W = 8,M,K / 8]>().reshape::<Chip,C,Sl,m![M,B / 8,L,B % 8,A]>()};
       let vr:VrfTensor<f32,Chip,C,Sl,m![M,B]>=device.sub.begin(bg)
          .fetch::<m![M],m![B]>()
          .fetch_cast::<f32>()
          .collect::<m![M,B / 8],m![B % 8]>()
          .to_vrf();
       device.main.begin(wg)
           .fetch::<m![M,B / 8,L],m![B % 8,A]>()
           .fetch_table_lookup::<f8e4m3>()
           .collect::<m![M,B / 8,L,B / 4 % 2],m![B % 4,A]>()
           .contract_outer::<m![M,B / 8,L],m![B % 8,A],_,_,_>(&x)
           .contract_packet::<m![B % 8]>()
           .contract_time::<m![M,B / 8]>()
           .contract_lane::<m![M,B / 8],m![B % 8]>(LaneMode::Sequential)
           .vector_init()
           .vector_intra_slice_tag(TagMode::Zero)
           .vector_narrow_split::<m![M,B / 8,B / 4 % 2],m![B % 4]>()
           .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0),&vr)
           .vector_intra_slice_reduce::<B,m![M],m![1 # 4]>(IntraSliceReduceOpF32::Add)
           .vector_widen_pad::<m![1 # 8]>()
           .vector_final()
           .commit_trim::<m![1 # 2]>()
           .commit_view(y.view_mut().tile::<m![G],1,m![1 #{!} 3,M,1 # 2]>(i));
   }
   y.to_hbm(&mut device.tdma)
}
