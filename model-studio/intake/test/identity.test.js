import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { exportJWK, generateKeyPair, SignJWT } from 'jose';
import { createAccount, keyringEncryption } from '../auth.js';

test('local sign-in keeps identity separate from plan access and encrypts saved credentials', async (t) => {
  const { publicKey, privateKey } = await generateKeyPair('RS256');
  const auth = 'https://auth.openai.com';
  const folder = await mkdtemp(new URL('../.test-', import.meta.url));
  t.after(() => rm(folder, { recursive: true, force: true }));
  let secret,
    nonce,
    allow = false;
  const client = createAccount(
    folder,
    keyringEncryption({
      async getPassword() {
        return secret;
      },
      async setPassword(v) {
        secret = v;
      },
    }),
  );
  const fetchLocal = globalThis.fetch;
  t.mock.method(globalThis, 'fetch', async (input, options) => {
    const url = new URL(input.url ?? input);
    if (url.origin === 'https://api.openai.com') {
      assert.equal(
        new Headers(options?.headers ?? input.headers).get('authorization'),
        'Bearer test-access',
      );
      if (url.pathname === '/v1/models')
        return Response.json({ models: [{ visibility: 'list', display_name: '测试', slug: 'mock' }] });
      assert.equal(url.pathname, '/v1/responses');
      const submitted = JSON.parse(options?.body ?? (await input.text()));
      assert.equal(submitted.store, false);
      assert.equal(submitted.instructions, '合成测试');
      assert.equal(submitted.input[0].content, '测试要求');
      const events = [
        { type: 'response.output_text.delta', delta: 'ok' },
        { type: 'response.completed' },
      ];
      return new Response(events.map((event) => 'data: ' + JSON.stringify(event) + '\n\n').join(''), {
        headers: { 'Content-Type': 'text/event-stream' },
      });
    }
    assert.equal(url.origin, auth);
    switch (url.pathname) {
      case '/.well-known/openid-configuration':
        return Response.json({
          issuer: auth,
          authorization_endpoint: auth + '/authorize',
          token_endpoint: auth + '/token',
          jwks_uri: auth + '/keys',
          revocation_endpoint: auth + '/revoke',
        });
      case '/keys':
        return Response.json({
          keys: [{ ...(await exportJWK(publicKey)), kid: 'sample', alg: 'RS256' }],
        });
      case '/token': {
        const id = await new SignJWT({ nonce, email: 'test@example.invalid' })
          .setProtectedHeader({ alg: 'RS256', kid: 'sample' })
          .setIssuer(auth)
          .setAudience('test-registration')
          .setSubject('test-account')
          .setIssuedAt()
          .setExpirationTime('5m')
          .sign(privateKey);
        return Response.json({
          id_token: id,
          access_token: 'test-access',
          refresh_token: 'test-refresh',
          token_type: 'Bearer',
          expires_in: 3600,
          scope: 'openid offline_access' + (allow ? ' chatgpt.tokens.use.direct' : ''),
        });
      }
      case '/revoke':
        return new Response();
      default:
        throw Error('Unexpected network request');
    }
  });
  for (allow of [false, true]) {
    const { url } = await client.start({ reconsent: allow });
    const q = new URL(url).searchParams;
    nonce = q.get('nonce');
    assert.equal(q.get('client_id'), allow ? 'test-registration' : 'dynamic_agent_client');
    const callback = new URL(q.get('redirect_uri'));
    callback.search = new URLSearchParams({
      state: q.get('state'),
      client_id: 'test-registration',
      code: 'test-code',
    });
    assert.equal((await fetchLocal(callback)).status, 200);
    let state;
    for (let i = 0; i < 100; i++) {
      state = await client.state();
      if (!state.pending) break;
      await new Promise((resolve) => setTimeout(resolve, 15));
    }
    assert.equal(state.connected, true, state.error);
    assert.equal(state.sharing, allow);
    assert.equal(state.name, 'test@example.invalid');
    assert.doesNotMatch(JSON.stringify(state), /test-access|test-refresh/);
    assert.doesNotMatch(
      await readFile(folder + '/chatgpt-auth.json', 'utf8'),
      /test-access|test-refresh|test@example/,
    );
  }
  assert.equal((await client.listModels())[0].slug, 'mock');
  const completion = await client.streamResponse({
    model: 'mock',
    instructions: '合成测试',
    input: '测试要求',
  });
  assert.equal(completion.text, 'ok');
  const state = await client.disconnect();
  assert.equal(state.connected, false);
  assert.equal(state.sharing, false);
});
