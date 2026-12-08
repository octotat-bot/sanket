"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Navigation() {
  const path = usePathname();
  const links = [["/", "Live"], ["/practice", "Practice"], ["/dictionary", "Dictionary"], ["/model-card", "Model card"], ["/benchmark", "Benchmark"]];
  return <header className="site-header"><div className="site-bar">
    <Link href="/" className="brand" aria-label="Sanket home"><span className="brand-mark" aria-hidden>∿</span>Sanket</Link>
    <nav aria-label="Main navigation">{links.map(([href, title]) =>
      <Link key={href} aria-current={(href === "/" ? path === "/" : path.startsWith(href)) ? "page" : undefined} href={href}>{title}</Link>)}</nav>
  </div></header>;
}
