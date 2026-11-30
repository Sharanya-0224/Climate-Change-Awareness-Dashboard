import React, { useEffect, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import { postCo2Growth } from '../api/client';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import { RiverWaveIcon } from '../components/common/Doodles';
import ModelHeader from '../components/model-page/ModelHeader';
import DemoTrafficSection from '../components/model-page/DemoTrafficSection';
import Co2GrowthForm, { M2_START } from '../components/co2-growth/Co2GrowthForm';
import Co2GrowthResult from '../components/co2-growth/Co2GrowthResult';
import Co2HistoryChart from '../components/co2-growth/Co2HistoryChart';
import YearPicker from '../components/co2-growth/YearPicker';
import FuturePath from '../components/co2-growth/FuturePath';
import { loadYears, postM2Split, toRequest } from '../components/co2-growth/m2Data';

const model = MODEL_BY_KEY.m2;

const HOW_IT_WORKS = [
  'Each year people put CO₂ into the air; oceans, forests and soils take part of it back.',
  'The model learned how much of each year’s emissions stays in the air, from every year since 1960 (Global Carbon Budget).',
  'El Niño is the natural part: in El Niño years land takes up less CO₂, so the rise is bigger.',
  'It was tested on years it never saw (three walk-forward exams) before it could be served.',
];

const CANNOT = [
  'It predicts one year’s rise, not the CO₂ level decades ahead.',
  'It does not know about volcanoes, wildfires or policy changes.',
  'Values far outside the years it learned from (for example emissions far above today) are a rough what-if.',
];

const asText = (o) => ({
  total_emissions_gtc: String(o.total_emissions_gtc),
  nino34: String(o.nino34),
  nino34_lag1: String(o.nino34_lag1),
});

export default function Co2GrowthTab() {
  const { health } = useOutletContext();
  const [values, setValues] = useState(M2_START);
  const [years, setYears] = useState(null);
  const [yearsError, setYearsError] = useState('');
  const [year, setYear] = useState(null);

  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [split, setSplit] = useState(null);
  const [error, setError] = useState('');
  const [splitError, setSplitError] = useState('');
  const [resultYear, setResultYear] = useState(null);

  const [history, setHistory] = useState(null);
  const [historyError, setHistoryError] = useState('');
  const [future, setFuture] = useState(null);
  const [futureBusy, setFutureBusy] = useState(false);
  const [futureError, setFutureError] = useState('');

  // load the real years, then the every-year chart (one not-logged call)
  useEffect(() => {
    const controller = new AbortController();
    loadYears(controller.signal)
      .then(async (data) => {
        setYears(data);
        try {
          setHistory(await postM2Split(data.years.map(toRequest), controller.signal));
        } catch (e) {
          if (e.name !== 'AbortError') setHistoryError(e.message);
        }
      })
      .catch((e) => e.name !== 'AbortError' && setYearsError(e.message));
    return () => controller.abort();
  }, []);

  const chooseYear = (y) => {
    setYear(y);
    if (y) setValues(asText(toRequest(y)));
  };

  const changeValues = (next) => {
    // editing a value means it is no longer that real year
    if (year && JSON.stringify(next) !== JSON.stringify(asText(toRequest(year)))) setYear(null);
    setValues(next);
  };

  const predict = async (body) => {
    setBusy(true);
    setError('');
    setSplitError('');
    try {
      const answer = await postCo2Growth(body);       // a real user request (logged)
      setResult(answer);
      setResultYear(year);
      try {
        const s = await postM2Split([body]);          // the natural vs human split (not logged)
        setSplit(s);
      } catch (e) {
        setSplit(null);
        setSplitError(e.message);
      }
    } catch (e) {
      setResult(null);
      setSplit(null);
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const runFuture = async (rows, info) => {
    setFutureBusy(true);
    setFutureError('');
    try {
      const s = await postM2Split(rows.map(({ year: _y, ...r }) => r));   // not logged
      setFuture({ years: rows.map((r) => r.year), humanOnly: s.neutral_el_nino, ...info });
    } catch (e) {
      setFuture(null);
      setFutureError(e.message);
    } finally {
      setFutureBusy(false);
    }
  };

  // a what-if typed by the user (no real year chosen) is drawn on the chart as the next year
  const lastYear = years?.years?.[years.years.length - 1]?.year;
  const whatIf =
    result && split && !resultYear && lastYear
      ? { year: lastYear + 1, withNino: split.with_el_nino[0], humanOnly: split.neutral_el_nino[0] }
      : null;

  return (
    <div className="reveal-soft">
      <ModelHeader
        model={model}
        healthEntry={health?.models?.m2}
        prediction={result}
        mood="deep-teal"
        doodle={<RiverWaveIcon className="hidden md:block w-20 h-12" />}
      />
      <WaveDivider preset="teal-to-cream" />

      <SectionBand mood="cream" innerClassName="py-12 sm:py-16 space-y-16">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-start">
          <div className="lg:col-span-7 space-y-8">
            <div>
              <h2 className="font-serif text-3xl text-forest font-semibold">How fast does CO₂ build up?</h2>
              <p className="mt-2 text-soil max-w-xl">
                Pick a real year, or choose a future year and type the emissions and El Niño you expect. The model
                predicts how much the CO₂ in the air rises that year, and how much of that is El Niño.
              </p>
            </div>
            <YearPicker data={years} loadError={yearsError} selected={year} onSelect={chooseYear} />
            <Co2GrowthForm values={values} onChange={changeValues} onSubmit={predict} busy={busy} />
          </div>
          <div className="lg:col-span-5 lg:pl-8 lg:border-l lg:border-earth/15">
            <Co2GrowthResult result={result} split={split} year={resultYear} error={error} splitError={splitError} />
          </div>
        </div>

        <Co2HistoryChart
          years={years?.years}
          split={history}
          error={historyError}
          selectedYear={resultYear?.year}
          whatIf={whatIf}
          future={future}
        />

        <FuturePath years={years?.years} onRun={runFuture} busy={futureBusy} error={futureError} />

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
            <p className="mt-6 text-xs font-mono text-river">{model.endpoint} · split: POST /m2/split</p>
          </div>
        </div>

        <DemoTrafficSection model={model} send={postCo2Growth} />
      </SectionBand>
      <WaveDivider preset="cream-to-soil" />
    </div>
  );
}
