import React from 'react';
import { Link } from 'react-router-dom';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import { MountainRiverDoodle } from '../components/common/Doodles';

export default function NotFoundPage() {
  return (
    <div className="reveal-soft">
      <SectionBand mood="cream" innerClassName="py-20 text-center">
        <div className="max-w-md mx-auto flex flex-col items-center space-y-5">
          <MountainRiverDoodle
            className="w-64 h-44"
            stroke="var(--forest)"
            sunFill="var(--clay)"
            hillFill="var(--sage)"
            riverFill="var(--sand)"
          />
          <p className="text-xs uppercase tracking-widest text-earth font-semibold">404</p>
          <h1 className="font-serif text-4xl font-semibold text-forest">
            Outside the climate grid
          </h1>
          <p className="text-sm text-soil">
            The page you requested does not exist on this dashboard.
          </p>
          <Link
            to="/"
            className="px-5 py-2.5 rounded-organic bg-forest text-cream text-sm font-medium hover:bg-river transition-colors"
          >
            Back to Overview
          </Link>
        </div>
      </SectionBand>
      <WaveDivider preset="cream-to-soil" />
    </div>
  );
}
