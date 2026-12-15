//! Issue the router read and a static output matrix read early in one vISA region.
use furiosa_opt_std::prelude::*;
axes![Z=128, X=2304,H=8,G=3,D=128];
type Chip=m![1];
type C=m![X / 1152];
type Router=m![Z / 2, X % 1152 / 576, Z % 2];
type Sl=m![X % 1152 / 36,H];
#[device(chip=1)]
pub fn project(
    device: &mut Device,
    router: &HbmTensor<bf16,Chip,m![Z,X]>,
    dense: &HbmTensor<bf16,Chip,m![X,H,G,D]>
)->(HbmTensor<bf16,Chip,m![Z,X]>, HbmTensor<bf16,Chip,m![X,H,G,D]>) {
    let gate=router.to_dm::<C,Router,m![X % 576]>(&mut device.tdma);
    let mat=dense.to_dm::<C,Sl,m![X % 36,G,D]>(&mut device.tdma);
    (gate.to_hbm(&mut device.tdma),mat.to_hbm(&mut device.tdma))
}
