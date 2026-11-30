import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import AppShell from './components/layout/AppShell';
import OverviewPage from './pages/OverviewPage';
import RainTab from './pages/RainTab';
import CountryEmissionsTab from './pages/CountryEmissionsTab';
import Co2GrowthTab from './pages/Co2GrowthTab';
import IndiaTemperatureTab from './pages/IndiaTemperatureTab';
import NotFoundPage from './pages/NotFoundPage';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppShell />}>
          <Route index element={<OverviewPage />} />
          <Route path="rain" element={<RainTab />} />
          <Route path="country-emissions" element={<CountryEmissionsTab />} />
          <Route path="co2-growth" element={<Co2GrowthTab />} />
          <Route path="india-temperature" element={<IndiaTemperatureTab />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
