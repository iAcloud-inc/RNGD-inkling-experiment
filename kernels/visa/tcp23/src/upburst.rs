//! One activation stays in the TRF. Fetch packed weights through the
//! main-context LUT, form a scaled FP32 partial every 16 elements and
//! reduce in the same vector pipeline without a restored weight buffer.
use furiosa_opt_std::prelude::*;
axes![E=128, J=8, S=64, G=3, M=12, K=2304, B=144];
type Chip=m![1];
type C=m![J / 4];
type Sl=m![J % 4,S];
#[device(chip=1)]
pub fn project(
   device: &mut Device,
   act: &HbmTensor<f8e4m3,Chip,m![K]>,
   ids: &HbmTensor<i32,Chip,m![J]>,
   w0: &HbmTensor<f4e2m1,Chip,m![E,S,M,K]>,
   w1: &HbmTensor<f4e2m1,Chip,m![E,S,M,K]>,
   w2: &HbmTensor<f4e2m1,Chip,m![E,S,M,K]>,
   scales: &HbmTensor<f8e4m3,Chip,m![E,S,G,M,B]>,
) -> HbmTensor<f32,Chip,m![J,S,G,M]> {
   let isp:SpmTensor<i32,Chip,C,m![1 # 4],m![J % 4]>=ids.to_spm(&mut device.tdma);
   let a=act.to_dm::<C,Sl,m![K]>(&mut device.tdma);
   let b:DmTensor<f8e4m3,Chip,C,Sl,m![G,M,B]>=scales.gather::<m![E],m![S,G,M,B]>().by_positions::<m![J]>(&isp).to_dm(&mut device.tdma);
   let b:DmTensor<f8e4m3,Chip,C,Sl,m![G,M,K / 16]>=unsafe{b.reshape()};
   let mut y=DmTensor::<f32,Chip,C,Sl,m![G,M,1 # 2]>::new();
   let x:TrfTensor<f8e4m3,Chip,C,Sl,m![1],m![K]>=device.sub
       .begin(a.view()).fetch::<m![K / 32],m![K % 32]>()
       .collect::<m![K / 32],m![K % 32]>().to_trf();
   {
       let bg=b.view().tile::<m![G],1,m![1 # 3,M,K / 16]>(0);
       let packed:DmTensor<f4e2m1,Chip,C,Sl,m![M,K]>=w0.gather::<m![E],m![S,M,K]>().by_positions::<m![J]>(&isp).to_dm(&mut device.tdma);
       let wg=packed.view();
       let vr:VrfTensor<f32,Chip,C,Sl,m![M,K / 16]>=device.sub.begin(bg)
          .fetch::<m![M],m![K / 16]>()
          .fetch_cast::<f32>()
          .collect::<m![M,K / 128],m![K / 16 % 8]>()
          .to_vrf();
       device.main.begin(wg)
           .fetch::<m![M,K / 64],m![K % 64]>()
           .fetch_table_lookup::<f8e4m3>()
           .collect::<m![M,K / 32],m![K % 32]>()
           .contract_outer::<m![M,K / 64],m![K % 64],_,_,_>(&x)
           .contract_packet::<m![K / 16 % 4]>()
           .contract_time::<m![M,K / 64]>()
           .contract_lane::<m![M,K / 64],m![K / 16 % 4 # 8]>(LaneMode::Sequential)
           .vector_init()
           .vector_intra_slice_tag(TagMode::Zero)
           .vector_narrow_trim::<m![K / 16 % 4]>()
           .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0),&vr)
           .vector_intra_slice_reduce::<K,m![M],m![1 # 4]>(IntraSliceReduceOpF32::Add)
           .vector_widen_pad::<m![1 # 8]>()
           .vector_final()
           .commit_trim::<m![1 # 2]>()
           .commit_view(y.view_mut().tile::<m![G],1,m![1 #{!} 3,M,1 # 2]>(0));
   }
   {
       let bg=b.view().tile::<m![G],1,m![1 # 3,M,K / 16]>(1);
       let packed:DmTensor<f4e2m1,Chip,C,Sl,m![M,K]>=w1.gather::<m![E],m![S,M,K]>().by_positions::<m![J]>(&isp).to_dm(&mut device.tdma);
       let wg=packed.view();
       let vr:VrfTensor<f32,Chip,C,Sl,m![M,K / 16]>=device.sub.begin(bg)
          .fetch::<m![M],m![K / 16]>()
          .fetch_cast::<f32>()
          .collect::<m![M,K / 128],m![K / 16 % 8]>()
          .to_vrf();
       device.main.begin(wg)
           .fetch::<m![M,K / 64],m![K % 64]>()
           .fetch_table_lookup::<f8e4m3>()
           .collect::<m![M,K / 32],m![K % 32]>()
           .contract_outer::<m![M,K / 64],m![K % 64],_,_,_>(&x)
           .contract_packet::<m![K / 16 % 4]>()
           .contract_time::<m![M,K / 64]>()
           .contract_lane::<m![M,K / 64],m![K / 16 % 4 # 8]>(LaneMode::Sequential)
           .vector_init()
           .vector_intra_slice_tag(TagMode::Zero)
           .vector_narrow_trim::<m![K / 16 % 4]>()
           .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0),&vr)
           .vector_intra_slice_reduce::<K,m![M],m![1 # 4]>(IntraSliceReduceOpF32::Add)
           .vector_widen_pad::<m![1 # 8]>()
           .vector_final()
           .commit_trim::<m![1 # 2]>()
           .commit_view(y.view_mut().tile::<m![G],1,m![1 #{!} 3,M,1 # 2]>(1));
   }
   {
       let bg=b.view().tile::<m![G],1,m![1 # 3,M,K / 16]>(2);
       let packed:DmTensor<f4e2m1,Chip,C,Sl,m![M,K]>=w2.gather::<m![E],m![S,M,K]>().by_positions::<m![J]>(&isp).to_dm(&mut device.tdma);
       let wg=packed.view();
       let vr:VrfTensor<f32,Chip,C,Sl,m![M,K / 16]>=device.sub.begin(bg)
          .fetch::<m![M],m![K / 16]>()
          .fetch_cast::<f32>()
          .collect::<m![M,K / 128],m![K / 16 % 8]>()
          .to_vrf();
       device.main.begin(wg)
           .fetch::<m![M,K / 64],m![K % 64]>()
           .fetch_table_lookup::<f8e4m3>()
           .collect::<m![M,K / 32],m![K % 32]>()
           .contract_outer::<m![M,K / 64],m![K % 64],_,_,_>(&x)
           .contract_packet::<m![K / 16 % 4]>()
           .contract_time::<m![M,K / 64]>()
           .contract_lane::<m![M,K / 64],m![K / 16 % 4 # 8]>(LaneMode::Sequential)
           .vector_init()
           .vector_intra_slice_tag(TagMode::Zero)
           .vector_narrow_trim::<m![K / 16 % 4]>()
           .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0),&vr)
           .vector_intra_slice_reduce::<K,m![M],m![1 # 4]>(IntraSliceReduceOpF32::Add)
           .vector_widen_pad::<m![1 # 8]>()
           .vector_final()
           .commit_trim::<m![1 # 2]>()
           .commit_view(y.view_mut().tile::<m![G],1,m![1 #{!} 3,M,1 # 2]>(2));
   }
   y.to_hbm(&mut device.tdma)
}
