import Link from 'next/link';
import { REPO_URL } from '@/lib/site';
import styles from './page.module.css';

const steps = [
  {
    title: 'Ask',
    text: 'Totals, rates, margins and trends in plain language. The answer repeats the filters it applied and how many rows matched.',
  },
  {
    title: 'Explain',
    text: '“Why did sales drop?” compares the two periods across every dimension and starts with where the change is concentrated.',
  },
  {
    title: 'Predict',
    text: 'Train a model on a column, compare it with a simple baseline, then score a new file and see how far its data has drifted.',
  },
];

export default function Home() {
  return (
    <div className={styles.page}>
      <section className={styles.hero}>
        <h1>Ask questions of your data. Check the evidence.</h1>
        <p className={styles.intro}>
          A language model turns your question into a plan. Ordinary code validates the plan and
          computes every number, and each answer links to the table behind it.
        </p>
        <div className={styles.actions}>
          <Link className={styles.primary} href="/app/datasets">
            Open the app
          </Link>
          <a className={styles.secondary} href={REPO_URL} target="_blank" rel="noreferrer">
            View on GitHub
          </a>
        </div>
      </section>
      <section className={styles.details} aria-label="What it does">
        {steps.map(({ title, text }) => (
          <div key={title}>
            <h2>{title}</h2>
            <p>{text}</p>
          </div>
        ))}
      </section>
    </div>
  );
}
