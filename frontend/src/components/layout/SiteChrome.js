'use client';

import { usePathname } from 'next/navigation';

// The header and footer belong to the public pages. Pages under /app have their own shell.
export default function SiteChrome({ header, footer, children }) {
  const pathname = usePathname();
  if (pathname === '/app' || pathname?.startsWith('/app/')) return children;

  return (
    <>
      {header}
      <main>{children}</main>
      {footer}
    </>
  );
}
