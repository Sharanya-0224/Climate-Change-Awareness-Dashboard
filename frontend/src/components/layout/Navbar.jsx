import React, { useState } from 'react';
import { Link, NavLink } from 'react-router-dom';
import { NAV_ITEMS } from '../../config/models';
import { GRAFANA_URL } from '../../api/client';

export default function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="bg-deep-teal text-cream sticky top-0 z-40 border-b border-river/60">
      <div className="max-w-6xl mx-auto px-5 sm:px-8 h-16 flex items-center justify-between gap-4">
        {/* Brand */}
        <Link
          to="/"
          className="flex items-center gap-3 text-cream hover:text-sand transition-colors shrink-0"
          onClick={() => setMenuOpen(false)}
        >
          <svg
            viewBox="0 0 28 28"
            fill="none"
            className="w-7 h-7 shrink-0"
            aria-hidden="true"
          >
            <circle cx="14" cy="14" r="12" fill="var(--pine-sage)" />
            <path
              d="M7,16 C10,12 13,18 16,14 C19,10 21,15 23,13"
              stroke="var(--cream)"
              strokeWidth="1.7"
              strokeLinecap="round"
            />
            <path
              d="M9,20 C12,17 15,21 19,18"
              stroke="var(--sand)"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          <span className="font-serif text-xl sm:text-2xl font-semibold tracking-tight">
            Climate Change Awareness
          </span>
        </Link>

        {/* Desktop Nav */}
        <nav aria-label="Primary navigation" className="hidden lg:flex items-center gap-1">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.route}
              to={item.route}
              end={item.route === '/'}
              className={({ isActive }) =>
                `px-3 py-1.5 rounded-organic text-sm transition-colors ${
                  isActive
                    ? 'bg-river text-cream font-medium'
                    : 'text-cream/85 hover:text-sand hover:bg-river/40'
                }`
              }
            >
              {item.shortLabel || item.label}
            </NavLink>
          ))}
        </nav>

        {/* Grafana External Action + Mobile Toggle */}
        <div className="flex items-center gap-3">
          {GRAFANA_URL && (
            <a
              href={GRAFANA_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="hidden sm:inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-organic bg-terracotta text-cream text-sm font-medium hover:bg-rust transition-colors"
            >
              <span>Grafana</span>
              <svg viewBox="0 0 16 16" fill="none" className="w-3.5 h-3.5" aria-hidden="true">
                <path
                  d="M6,3.5 L12.5,3.5 L12.5,10 M12.5,3.5 L4.5,11.5"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </a>
          )}

          <button
            type="button"
            aria-label="Toggle navigation menu"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((prev) => !prev)}
            className="lg:hidden p-2 rounded-organic text-cream hover:bg-river transition-colors"
          >
            <svg viewBox="0 0 24 24" fill="none" className="w-6 h-6" aria-hidden="true">
              {menuOpen ? (
                <path
                  d="M6,6 L18,18 M18,6 L6,18"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
              ) : (
                <path
                  d="M4,7 L20,7 M4,12 L20,12 M4,17 L20,17"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                />
              )}
            </svg>
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {menuOpen && (
        <nav
          aria-label="Mobile navigation"
          className="lg:hidden bg-river text-cream px-5 pb-5 pt-2 space-y-1 border-t border-deep-teal/40"
        >
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.route}
              to={item.route}
              end={item.route === '/'}
              onClick={() => setMenuOpen(false)}
              className={({ isActive }) =>
                `block px-3 py-2 rounded-organic text-sm transition-colors ${
                  isActive ? 'bg-deep-teal text-sand font-medium' : 'text-cream hover:bg-deep-teal/40'
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
          {GRAFANA_URL && (
            <a
              href={GRAFANA_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="mt-2 inline-flex items-center gap-2 px-3.5 py-2 rounded-organic bg-terracotta text-cream text-sm font-medium"
            >
              Open Grafana Monitoring
            </a>
          )}
        </nav>
      )}
    </header>
  );
}
