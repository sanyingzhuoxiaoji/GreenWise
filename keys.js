import {mkdirSync,readFileSync,renameSync,rmSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';

const dir=join(import.meta.dir,'.local');
// The caller passes only provider IDs from the server's fixed model list.
export function readKey(provider){
  try{return readFileSync(join(dir,provider+'.key'),'utf8').trim()}
  catch(e){if(e.code==='ENOENT')return '';throw e}
}
export function saveKey(provider,key){
  const file=join(dir,provider+'.key');
  if(key===null){rmSync(file,{force:true});return}
  if(typeof key!=='string'||!/^[!-~]{1,512}$/.test(key))throw new Error('invalid key');
  mkdirSync(dir,{recursive:true,mode:0o700});
  const temp=file+'.tmp';
  writeFileSync(temp,key,{mode:0o600});
  renameSync(temp,file);
}
