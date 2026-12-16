import {controller} from './controller.mjs';
import {verify} from './window-core.mjs';

const schema='pagemoe-timing-1';
// Persist only measured pairs, never IDs, routes, paths or activations.
export function saveTimings(choices,positions,engine){
  const {dense,queue}=controller(choices).choices;
  verify(dense&&queue,'Need a dual bank with repeated expert demand');
  return {schema,positions,engine,dense:dense.pairs,queue:queue.pairs};
}
export function loadTimings(record,positions,engine){
  verify(record?.schema===schema&&record.positions===positions&&record.engine===engine,
    'Recalibrate for this runtime or input size');
  return controller({dense:{pairs:record.dense},queue:{pairs:record.queue}}).choices;
}
