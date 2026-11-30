import React from 'react';
import { Outlet } from 'react-router-dom';
import Navbar from './Navbar';
import Footer from './Footer';
import ModelStatusStrip from '../common/ModelStatusStrip';
import { useHealth } from '../../hooks/useHealth';

export default function AppShell() {
  const { health, loading, error, refresh } = useHealth();

  return (
    <div className="min-h-screen flex flex-col bg-cream text-soil">
      <Navbar />
      <ModelStatusStrip
        health={health}
        loading={loading}
        error={error}
        onRefresh={refresh}
      />
      <main className="flex-1">
        <Outlet context={{ health, healthLoading: loading, healthError: error, refreshHealth: refresh }} />
      </main>
      <Footer />
    </div>
  );
}
