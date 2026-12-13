import Link from 'next/link';
import { REPO_URL } from '@/lib/site';
import styles from './Header.module.css';

export default function Header() {
  return (
    <header className={styles.header}>
      <nav className={styles.nav} aria-label="Main">
        <Link href="/" className={styles.logo}>
          Neural <em>Analyst</em>
        </Link>
        <div className={styles.links}>
          <a href={REPO_URL} target="_blank" rel="noreferrer" className={styles.link}>
            GitHub
          </a>
          <Link href="/login" className={styles.link}>
            Log in
          </Link>
          <Link href="/app/datasets" className={styles.open}>
            Open the app
          </Link>
        </div>
      </nav>
    </header>
  );
}
