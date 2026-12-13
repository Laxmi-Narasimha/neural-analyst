'use client';

import Link from 'next/link';
import { useRouter } from 'next/navigation';
import AuthForm, { Field } from '@/components/auth/AuthForm';
import api from '@/lib/api';

export default function RegisterPage() {
  const router = useRouter();

  const register = async ({ name, email, password, inviteCode }) => {
    await api.register(email, password, name, 'analyst', inviteCode);
    await api.login(email, password);
    router.replace('/app/dashboard');
  };

  return (
    <AuthForm
      title="Create an account"
      submitLabel="Create account"
      onSubmit={register}
      footer={
        <>
          Already registered? <Link href="/login">Log in</Link>
        </>
      }
    >
      <Field label="Name" name="name" autoComplete="name" required />
      <Field label="Email" name="email" type="email" autoComplete="email" required />
      <Field
        label="Password"
        name="password"
        type="password"
        autoComplete="new-password"
        minLength={8}
        hint="At least 8 characters"
        required
      />
      <Field
        label="Invite code"
        name="inviteCode"
        autoComplete="off"
        hint="Only if this server asks for one"
      />
    </AuthForm>
  );
}
