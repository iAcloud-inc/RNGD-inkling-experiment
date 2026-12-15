//! Stream 16-level codes and apply the HBM fetch LUT before contraction.
use furiosa_opt_std::prelude::*;
axes![E=128, J=8, S=64, M=36, K=1152, B=72];
type Chip=m![1];
type C=m![J / 4];
type Sl=m![J % 4,S];
#[device(chip=1)]
pub fn project(
   device: &mut Device,
   act: &HbmTensor<f8e4m3,Chip,m![J,K]>,
   ids: &HbmTensor<i32,Chip,m![J]>,
   weights: &HbmTensor<f4e2m1,Chip,m![E,S,M,K]>,
) -> HbmTensor<f32,Chip,m![J,S,M]> {
   let isp:SpmTensor<i32,Chip,C,m![1 # 4],m![J % 4]>=ids.to_spm(&mut device.tdma);
   let broadcast=act.to_dm::<C,m![J % 4,1 # 64],m![K]>(&mut device.tdma);
   let a:DmTensor<f8e4m3,Chip,C,Sl,m![K]>=broadcast.to_dm::<Chip,C,Sl,m![K]>(&mut device.tdma);
   let w:DmTensor<f4e2m1,Chip,C,Sl,m![M,K]>=weights.gather::<m![E],m![S,M,K]>().by_positions::<m![J]>(&isp).to_dm(&mut device.tdma);
   let x:TrfTensor<f8e4m3,Chip,C,Sl,m![1],m![K]>=device.sub
       .begin(a.view()).fetch::<m![K / 32],m![K % 32]>()
       .collect::<m![K / 32],m![K % 32]>().to_trf();
   let y:DmTensor<f32,Chip,C,Sl,m![M,1 # 2]>=device.main.begin(w.view())
       .fetch::<m![M,K / 64],m![K % 64]>()
       .fetch_table_lookup::<f8e4m3>()
       .collect::<m![M,K / 32],m![K % 32]>()
       .contract_outer::<m![M,K / 64],m![K % 64],_,_,_>(&x)
       .contract_packet::<m![1]>()
       .contract_time::<m![M]>()
       .contract_lane::<m![M],m![1 # 8]>(LaneMode::Sequential)
       .commit_trim::<m![1 # 2]>()
       .commit();
   y.to_hbm(&mut device.tdma)
}
