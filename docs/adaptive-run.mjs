import {execute} from './chain.mjs';
import {verify} from './window-core.mjs';

export const variants=['four','fourSerial','plain','plainSerial','auto','joined','learn','reuse','pipeline','forecast'];
export async function runAdaptive(module,bank,method,progress,inspect,profile){
  verify(variants.includes(method));
  const pipeline=['pipeline','forecast'].includes(method);
  const grouped=pipeline||['joined','learn','reuse'].includes(method);
  if(method==='reuse')verify(profile?.dense&&profile?.queue,'Missing learned timings');
  const options={four:true,grouped,pipeline,predict:method==='forecast',adapt:['auto','learn','reuse'].includes(method),
    plain:method.startsWith('plain'),profile:method==='reuse'?profile:null};
  const result=await execute(module,bank,method.endsWith('Serial')?'packedSerial':'packed',
    progress,inspect,options);
  return {...result,method};
}
