// node run.mjs <module directory> <module> <D> <roots> <steps> [<D> <roots> <steps> …]
// Runs each cycle in one instance and prints its results on one line.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
// a method that is missing ends the module: say where, all the way up
Error.stackTraceLimit = 100;
const [directory, name, ...numbers] = process.argv.slice(2);
const { instantiate } = await import(pathToFileURL(`${directory}/whisk.mjs`));
const julia = await instantiate(fs.readFileSync(`${directory}/${name}`));
for (let i = 0; i < numbers.length; i += 3) {
  julia.exports.cycle(...numbers.slice(i, i + 3).map(BigInt));
  const values = Array.from({ length: 12 }, (_, k) => julia.exports.result(BigInt(k + 1)));
  console.log('RESULT ' + values.join(' '));
}
