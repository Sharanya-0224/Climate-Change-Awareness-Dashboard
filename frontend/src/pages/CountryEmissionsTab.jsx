import React, { useEffect, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import { postCountryEmissions } from '../api/client';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import { BotanicalSprigDoodle } from '../components/common/Doodles';
import ModelHeader from '../components/model-page/ModelHeader';
import DemoTrafficSection from '../components/model-page/DemoTrafficSection';
import EmissionsForm, { M1_START } from '../components/emissions/EmissionsForm';
import EmissionsResult from '../components/emissions/EmissionsResult';
import EmissionsPathChart from '../components/emissions/EmissionsPathChart';
import CountryPicker from '../components/emissions/CountryPicker';
import { loadCountries, postM1Path } from '../components/emissions/m1Data';

const model = MODEL_BY_KEY.m1;

const HOW_IT_WORKS = [
  'Starts from the country’s last known yearly emissions.',
  'Grows them by one rule learned from how emissions followed population and income in all countries, 1965–2022 (Our World in Data).',
  'Was tested on years it never saw, up to 12 years ahead. Further than that is flagged.',
  'Every answer is logged with the model version, and checked for drift every week.',
];

const CANNOT = [
  'It does not know a country’s policies, energy mix or events: only population and income.',
  'Choosing a country only fills in that country’s real numbers; the rule is the same for every country.',
  'It is a what-if tool for awareness, not an official forecast.',
];

export default function CountryEmissionsTab() {
  const { health } = useOutletContext();
  const [values, setValues] = useState(M1_START);
  const [countries, setCountries] = useState(null);
  const [countriesError, setCountriesError] = useState('');
  const [country, setCountry] = useState(null);

  const [busy, setBusy] = useState(false);
  const [request, setRequest] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [path, setPath] = useState(null);
  const [pathError, setPathError] = useState('');
  const [chartCountry, setChartCountry] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    loadCountries(controller.signal)
      .then(setCountries)
      .catch((e) => e.name !== 'AbortError' && setCountriesError(e.message));
    return () => controller.abort();
  }, []);

  const chooseCountry = (c) => {
    setCountry(c);
    if (c) setValues((v) => ({ ...v, co2_last_mt: String(c.co2_last_mt) }));
  };

  const useTrend = (t) =>
    setValues((v) => ({
      ...v,
      population_change_pct: String(t.population_change_pct),
      income_change_pct: String(t.income_change_pct),
    }));

  const changeValues = (next) => {
    // typing a different starting level means it is no longer that country's number
    if (country && next.co2_last_mt !== String(country.co2_last_mt)) setCountry(null);
    setValues(next);
  };

  const predict = async (body) => {
    setBusy(true);
    setError('');
    setPathError('');
    try {
      const answer = await postCountryEmissions(body);   // no scenario header: a real user request (logged)
      setRequest(body);
      setResult(answer);
      setChartCountry(country);
      try {
        setPath(await postM1Path(body));                 // the chart's points (not logged)
      } catch (e) {
        setPath(null);
        setPathError(e.message);
      }
    } catch (e) {
      setResult(null);
      setPath(null);
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="reveal-soft">
      <ModelHeader
        model={model}
        healthEntry={health?.models?.m1}
        prediction={result}
        mood="forest"
        doodle={<BotanicalSprigDoodle className="hidden md:block w-24 h-28" stroke="var(--cream)" />}
      />
      <WaveDivider preset="forest-to-cream" />

      <SectionBand mood="cream" innerClassName="py-12 sm:py-16 space-y-16">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-start">
          <div className="lg:col-span-7 space-y-8">
            <div>
              <h2 className="font-serif text-3xl text-forest font-semibold">Try a what-if</h2>
              <p className="mt-2 text-soil max-w-xl">
                Pick a country (or type your own numbers) and how it changes. The model projects its yearly CO₂
                emissions.
              </p>
            </div>
            <CountryPicker
              data={countries}
              loadError={countriesError}
              selected={country}
              onSelect={chooseCountry}
              yearsAhead={values.years_ahead}
              onUseTrend={useTrend}
            />
            <EmissionsForm values={values} onChange={changeValues} onSubmit={predict} busy={busy} />
          </div>
          <div className="lg:col-span-5 lg:pl-8 lg:border-l lg:border-earth/15">
            <EmissionsResult request={request} result={result} error={error} />
          </div>
        </div>

        <EmissionsPathChart request={request} path={result ? path : null} country={chartCountry} error={result ? pathError : ''} />

        <div className="grid grid-cols-1 md:grid-cols-2 gap-12">
          <div>
            <h2 className="font-serif text-2xl text-forest font-semibold">How it works</h2>
            <ol className="mt-4 space-y-3 text-soil">
              {HOW_IT_WORKS.map((line, i) => (
                <li key={i} className="flex gap-3">
                  <span className="font-serif text-2xl leading-none text-terracotta w-6 shrink-0">{i + 1}</span>
                  <span>{line}</span>
                </li>
              ))}
            </ol>
          </div>
          <div>
            <h2 className="font-serif text-2xl text-forest font-semibold">What it cannot do</h2>
            <ul className="mt-4 space-y-3 text-soil">
              {CANNOT.map((line, i) => (
                <li key={i} className="flex items-start gap-3">
                  <span className="inline-block w-2 h-2 rounded-full mt-2.5 shrink-0 bg-clay" aria-hidden="true" />
                  <span>{line}</span>
                </li>
              ))}
            </ul>
            <p className="mt-6 text-xs font-mono text-river">{model.endpoint} · chart: POST /m1/path</p>
          </div>
        </div>

        <DemoTrafficSection model={model} send={postCountryEmissions} />
      </SectionBand>
      <WaveDivider preset="cream-to-soil" />
    </div>
  );
}
