import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:http';
import test from 'node:test';
import { promisify } from 'node:util';
import { studio } from '../server.js';

async function launchAgain(t, server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => server.close());
  return promisify(execFile)(process.execPath, ['server.js'], {
    cwd: new URL('../', import.meta.url),
    env: { ...process.env, PORT: String(server.address().port) },
    timeout: 6000,
  });
}

test('duplicate launch prints the existing studio URL and exits successfully', async (t) => {
  const first = await studio();
  const { stdout, stderr } = await launchAgain(t, first);
  assert.ok(stdout.includes('http://127.0.0.1:' + first.address().port + '/'));
  assert.equal(stderr, '');
  assert.ok(first.listening);
});

test('an unrelated HTTP listener is left alone and the user gets a port hint', async (t) => {
  const other = createServer((req, res) => res.end('Unrelated service'));
  await assert.rejects(launchAgain(t, other), (error) => {
    assert.equal(error.code, 1);
    assert.match(error.stderr, /PORT=0/);
    assert.doesNotMatch(error.stderr, /Unhandled|EADDRINUSE/);
    return true;
  });
  assert.ok(other.listening);
});
