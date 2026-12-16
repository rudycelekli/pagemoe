import fs from 'node:fs';
import {classify,unpack} from '../docs/votes.mjs';
const data=JSON.parse(fs.readFileSync(0,'utf8'));
const table=unpack(fs.readFileSync(process.argv[2]));
const start=performance.now();
const predictions=data.map(t=>classify(table,t).id);
console.log(JSON.stringify({ms:performance.now()-start,predictions}));
