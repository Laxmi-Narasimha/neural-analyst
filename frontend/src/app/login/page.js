'use client';

import Link from 'next/link';
import { useRouter } from 'next/navigation';
import AuthForm, { Field } from '@/components/auth/AuthForm';
import api from '@/lib/api';

export default function LoginPage() {
  const router = useRouter();

  const login = async ({ email, password }) => {
    await api.login(email, password);
    router.replace('/app/dashboard');
  };

  return (
    <AuthForm
      title="Log in"
      submitLabel="Log in"
      onSubmit={login}
      footer={
        <>
          No account yet? <Link href="/register">Create one</Link>
        </>
      }
    >
      <Field label="Email" name="email" type="email" autoComplete="email" required />
      <Field
        label="Password"
        name="password"
        type="password"
        autoComplete="current-password"
        required
      />
    </AuthForm>
  );
}
