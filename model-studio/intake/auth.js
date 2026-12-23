import { createCipheriv, createDecipheriv, randomBytes } from 'node:crypto';
import { AsyncEntry } from '@napi-rs/keyring';
import { createChatGPT, CHATGPT_USAGE_URL } from '@siwc/local';

// Only encrypted SDK state is stored in the project. Never fall back to a file key.
export function keyringEncryption(entry) {
  // Keep the original keyring service so existing accounts remain readable.
  const vault = () =>
    (entry ??= new AsyncEntry('SurgClear', 'intake-v1', { linux: { store: 'secret-service' } }));
  async function key(create) {
    let secret = await vault().getPassword();
    if (!secret && create) {
      await vault().setPassword(randomBytes(32).toString('base64'));
      secret = await vault().getPassword();
    }
    if (!secret) throw Error('Key unavailable');
    return Buffer.from(secret, 'base64');
  }
  return {
    id: 'surgclear-keyring-v1',
    async isAvailable() {
      await vault().getPassword();
      return true;
    },
    async encrypt(text) {
      const iv = randomBytes(12);
      const cipher = createCipheriv('aes-256-gcm', await key(true), iv);
      const data = Buffer.concat([cipher.update(text, 'utf8'), cipher.final()]);
      return Buffer.concat([iv, cipher.getAuthTag(), data]);
    },
    async decrypt(data) {
      const cipher = createDecipheriv('aes-256-gcm', await key(false), data.subarray(0, 12));
      cipher.setAuthTag(data.subarray(12, 28));
      return Buffer.concat([cipher.update(data.subarray(28)), cipher.final()]).toString('utf8');
    },
  };
}

function friendly(code) {
  if (!code || code === 'cancelled') return '';
  if (code.startsWith('storage')) return '无法访问安全存储。请解锁系统钥匙串后重试。';
  return (
    {
      subscription_sharing_user_not_eligible: '当前账号或工作区不支持使用 ChatGPT 订阅。',
      subscription_sharing_v2_client_not_enabled: '此应用尚未获准使用 ChatGPT 订阅。',
      discovery_failed: '无法验证 OpenAI 的登录地址，请检查网络后重试。',
      account_mismatch: '此连接属于其他账号，请选择添加账号。',
      access_denied: '未授权登录，可以稍后重试。',
      network_error: '无法连接 OpenAI，请检查网络后重试。',
      revocation_failed: '已在本机退出，请在 ChatGPT 设置中确认是否已撤销授权。',
      callback_port_unavailable: '无法启动本机回调服务，请稍后重试。',
      connection_busy: '已有授权正在进行，请先完成或取消。',
    }[code] || '未完成 ChatGPT 授权。请检查网络和账号权限后重试。'
  );
}

export function createAccount(storageDir, credentialEncryption = keyringEncryption()) {
  let launch,
    pending = false,
    problem,
    retryUrl,
    operation;
  const client = createChatGPT({
    appId: 'surgclear.intake',
    appName: 'Surgical-RUA',
    storageDir,
    credentialEncryption,
    sendHostId: true,
    redirectPort: 0,
    openBrowser(url) {
      if (new URL(url).origin !== 'https://auth.openai.com') throw Error('Invalid authorization host');
      if (launch) {
        launch({ url });
        launch = null;
      } else {
        // An expired one-time code can prompt the SDK to launch another attempt.
        retryUrl = url;
      }
    },
  });
  return {
    listModels(signal) {
      return client.listModels({ signal });
    },
    streamResponse(options) {
      return client.streamResponse(options);
    },
    async state() {
      const running = pending;
      const s = await client.getSession();
      const profiles = await client.listProfiles().catch(() => []);
      return {
        retryUrl,
        connected: s.status === 'connected',
        sharing: s.sharing,
        pending: running || pending,
        name: s.identity?.email || s.identity?.name || s.profileLabel,
        active: s.profileId,
        usage: CHATGPT_USAGE_URL,
        profiles: profiles.map((p) => ({
          id: p.id,
          name: p.identity?.email || p.identity?.name || p.label,
        })),
        error: friendly(problem || s.error?.code),
      };
    },
    async start({ profileId, reconsent, newProfile }) {
      if (pending) return { error: friendly('connection_busy') };
      pending = true;
      problem = undefined;
      const result = new Promise((resolve) => {
        launch = resolve;
      });
      operation = client
        .signIn({
          profileId: typeof profileId === 'string' ? profileId : undefined,
          newProfile: newProfile === true,
          reconsent: reconsent === true,
        })
        .catch((e) => {
          problem = e.code || 'unknown';
          launch?.({ error: friendly(problem) });
        })
        .finally(() => {
          pending = false;
          launch = null;
          retryUrl = undefined;
        });
      return result;
    },
    async cancel() {
      client.cancelSignIn();
      await operation;
    },
    async disconnect() {
      problem = undefined;
      try {
        await client.disconnect();
      } catch (e) {
        problem = e.code || 'unknown';
      }
      return this.state();
    },
  };
}
