'use client';

import { useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { IconKey, IconServer, IconUser } from '@/components/icons';
import api from '@/lib/api';
import { DOCS_URL } from '@/lib/site';
import styles from './page.module.css';

const TABS = [
  { id: 'profile', label: 'Profile', Icon: IconUser },
  { id: 'system', label: 'System', Icon: IconServer },
  { id: 'billing', label: 'Billing', Icon: IconKey },
];

function Row({ label, value }) {
  return (
    <div className={styles.row}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function withLimit(used, limit) {
  return `${used || 0} / ${limit ?? 'unlimited'}`;
}

export default function SettingsPage() {
  const checkoutSucceeded = useSearchParams().get('billing') === 'success';
  const [activeTab, setActiveTab] = useState(checkoutSucceeded ? 'billing' : 'profile');
  const [data, setData] = useState(null);
  const [redirecting, setRedirecting] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([
      api.getCurrentUser(),
      api.getSubscriptionStatus(),
      api.getSystemInfo().catch(() => null),
    ])
      .then(([profile, subscription, system]) => setData({ profile, subscription, system }))
      .catch((err) => setError(err?.message || 'Failed to load settings'));
  }, []);

  const redirectTo = async (request, urlField) => {
    setRedirecting(true);
    setError(null);
    try {
      const session = await request();
      if (!session?.[urlField]) throw new Error('Billing is not configured on this server.');
      window.location.assign(session[urlField]);
    } catch (err) {
      setError(err?.message || 'Could not open billing');
      setRedirecting(false);
    }
  };

  if (!data) {
    return (
      <div className={styles.page}>
        <h1 className={styles.title}>Settings</h1>
        <p className={error ? styles.error : undefined}>{error || 'Loading…'}</p>
      </div>
    );
  }

  const { profile, subscription, system } = data;
  const plan = subscription?.plan || 'free';
  const usage = subscription?.usage || {};
  const limits = subscription?.limits || {};
  const hosted = subscription?.deployment_mode === 'saas';

  return (
    <div className={styles.page}>
      <h1 className={styles.title}>Settings</h1>
      {error && <p className={styles.error}>{error}</p>}
      {checkoutSucceeded && <p className={styles.notice}>Subscription updated.</p>}

      <div className={styles.tabs} role="tablist">
        {TABS.filter((tab) => tab.id !== 'billing' || hosted).map(({ id, label, Icon }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={activeTab === id}
            className={`${styles.tab} ${activeTab === id ? styles.active : ''}`}
            onClick={() => setActiveTab(id)}
          >
            <Icon size={18} />
            {label}
          </button>
        ))}
      </div>

      {activeTab === 'profile' && (
        <dl className={styles.card}>
          <Row label="Name" value={profile?.full_name || '—'} />
          <Row label="Email" value={profile?.email || '—'} />
          <Row label="Role" value={profile?.role || '—'} />
        </dl>
      )}

      {activeTab === 'system' && (
        <>
          <dl className={styles.card}>
            <Row label="Language model" value={system?.llm_model || '—'} />
            <Row label="API key" value={system?.llm_configured ? 'Configured' : 'Missing'} />
            <Row label="Background jobs" value={system?.job_executor || 'local'} />
            <Row label="Deployment mode" value={system?.deployment_mode || 'self_host'} />
          </dl>
          <p className={styles.help}>
            These come from <code>backend/.env</code>. See the{' '}
            <a href={DOCS_URL} target="_blank" rel="noreferrer">
              configuration guide
            </a>
            .
          </p>
        </>
      )}

      {activeTab === 'billing' && (
        <>
          <dl className={styles.card}>
            <Row label="Plan" value={plan} />
            <Row
              label="Preview sessions"
              value={withLimit(usage.talk_preview_used, limits.talk_preview_sessions)}
            />
            <Row
              label="Queries this month"
              value={withLimit(usage.monthly_queries, limits.monthly_queries)}
            />
          </dl>
          <div className={styles.actions}>
            {plan === 'free' ? (
              ['pro', 'enterprise'].map((target) => (
                <button
                  key={target}
                  type="button"
                  className={styles.button}
                  disabled={redirecting}
                  onClick={() =>
                    redirectTo(() => api.createCheckoutSession(target), 'checkout_url')
                  }
                >
                  Upgrade to {target}
                </button>
              ))
            ) : (
              <button
                type="button"
                className={styles.button}
                disabled={redirecting}
                onClick={() => redirectTo(() => api.openBillingPortal(), 'portal_url')}
              >
                Manage subscription
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}
