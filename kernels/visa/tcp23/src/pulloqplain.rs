use furiosa_opt_std::prelude::*;
axes![Z=128,X=2304,FOUT=3072,ALL=8704];
type Chip=m![1];
#[device(chip=1)]
pub fn project(device:&mut Device,
    gate: &HbmTensor<bf16,Chip,m![Z,X]>,
    out: &HbmTensor<f8e4m3,Chip,m![X,FOUT]>,
    packed: &HbmTensor<f8e4m3,Chip,m![ALL,X]>)->(HbmTensor<bf16,Chip,m![Z,X]>,HbmTensor<f8e4m3,Chip,m![X,FOUT]>,HbmTensor<f8e4m3,Chip,m![ALL,X]>){
    let gate=gate.to_dm::<m![X/1152],m![Z/2,X%1152/576,Z%2],m![X%576]>(&mut device.tdma);
    let out=out.to_dm::<m![X/1152],m![X%1152/36,FOUT/384],m![X%36,FOUT%384]>(&mut device.tdma);
    let packed=packed.to_dm::<m![ALL/4352],m![ALL%4352/17],m![ALL%17,X]>(&mut device.tdma);
    (gate.to_hbm(&mut device.tdma),out.to_hbm(&mut device.tdma),packed.to_hbm(&mut device.tdma))
}
