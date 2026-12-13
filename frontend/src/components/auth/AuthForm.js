'use client';

import { useState } from 'react';
import styles from './AuthForm.module.css';

export function Field({ label, name, hint, ...input }) {
  return (
    <div className={styles.field}>
      <label htmlFor={name}>{label}</label>
      <input id={name} name={name} {...input} />
      {hint && <span className={styles.hint}>{hint}</span>}
    </div>
  );
}

export default function AuthForm({ title, submitLabel, onSubmit, footer, children }) {
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(event.currentTarget));
    setBusy(true);
    setError(null);
    try {
      await onSubmit(values);
    } catch (err) {
      setError(err?.message || 'Something went wrong. Try again.');
      setBusy(false);
    }
  };

  return (
    <div className={styles.page}>
      <form className={styles.card} onSubmit={handleSubmit}>
        <h1>{title}</h1>
        {error && (
          <p className={styles.error} role="alert">
            {error}
          </p>
        )}
        {children}
        <button type="submit" className={styles.submit} disabled={busy}>
          {busy ? 'Please wait…' : submitLabel}
        </button>
        <p className={styles.footer}>{footer}</p>
      </form>
    </div>
  );
}
