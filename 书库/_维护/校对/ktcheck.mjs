import katex from './kt/node_modules/katex/dist/katex.mjs'; import fs from 'fs'; import path from 'path';
const root=process.argv[2]; let n=0,bad=[];
function walk(d){for(const f of fs.readdirSync(d)){const p=path.join(d,f); if(fs.statSync(p).isDirectory())walk(p); else if(p.endsWith('.md'))chk(p);}}
function chk(p){const s=fs.readFileSync(p,'utf8'); const L=s.split('\n');
 const re=/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g; let m;
 while((m=re.exec(s))){n++; const t=m[1]??m[2]; try{katex.renderToString(t.replace(/\\pmb/g,'\\boldsymbol'),{displayMode:!!m[1],strict:false,throwOnError:true,trust:true})}catch(e){bad.push([path.relative(root,p),s.slice(0,m.index).split('\n').length,t.slice(0,160),e.message.slice(0,110)])}}}
walk(root); console.log('公式',n,'不能渲染',bad.length); fs.writeFileSync('ktbad.json',JSON.stringify(bad,null,0)); for(const b of bad.slice(0,+(process.argv[3]||15)))console.log(b.join(' | '));
