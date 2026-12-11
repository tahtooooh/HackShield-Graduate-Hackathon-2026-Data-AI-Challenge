import React from 'react';

const sections = [
  { label: 'Submit a claim', href: '/' },
  { label: 'Track a claim', href: '/track' },
  { label: 'Reviewer workspace', href: '/agent' },
];

export function SiteLayout({ active, title, summary, children }) {
  return (
    <div className="site">
      <a className="skip-link" href="#main">Skip to main content</a>
      <header className="site-header">
        <div className="shell header-inner">
          <a href="/" className="identity" aria-label="AXA VeriClaim home">
            <img src="/axa-logo.png" alt="AXA" width="42" height="42" />
            <span>VeriClaim</span>
          </a>
          <nav className="site-nav" aria-label="Main navigation">
            {sections.map(({ label, href }) => (
              <a key={href} href={href} aria-current={active === href ? 'page' : undefined}>{label}</a>
            ))}
          </nav>
        </div>
      </header>
      <div className="masthead">
        <div className="shell masthead-inner">
          <div>
            <p className="line-of-business">Motor insurance</p>
            <h1>{title}</h1>
            <p>{summary}</p>
          </div>
        </div>
      </div>
      {children}
      <footer className="site-footer">
        <div className="shell">
          <span>VeriClaim · Team APOLLO</span>
          <span>HackShield demo · Synthetic claims only</span>
        </div>
      </footer>
    </div>
  );
}
