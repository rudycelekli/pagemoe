import {execute} from './chain.mjs';
import {verify} from './window-core.mjs';

export const variants=['four','fourSerial','plain','plainSerial','auto'];
export async function runAdaptive(module,bank,method,progress,inspect,profile){
  verify(variants.includes(method));
  const options={four:true,adapt:method==='auto',plain:method.startsWith('plain'),profile};
  const result=await execute(module,bank,method.endsWith('Serial')?'packedSerial':'packed',
    progress,inspect,options);
  return {...result,method};
}
