import React, { useEffect, useMemo, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import { postIndiaTemperature } from '../api/client';
import SectionBand from '../components/common/SectionBand';
import WaveDivider from '../components/common/WaveDivider';
import { SunHillsDoodle } from '../components/common/Doodles';
import ModelHeader from '../components/model-page/ModelHeader';
import DemoTrafficSection from '../components/model-page/DemoTrafficSection';
import PlacePicker from '../components/temperature/PlacePicker';
import TempForm from '../components/temperature/TempForm';
import TempResult from '../components/temperature/TempResult';
import TempHistoryChart from '../components/temperature/TempHistoryChart';
import TempFuturePath from '../components/temperature/TempFuturePath';
import IndiaTempMap from '../components/temperature/IndiaTempMap';
import {
  MONTHS,
  NINO_KEYS,
  loadGrid,
  measuredRows,
  measuredWarming,
  postM3Split,
  yearlyMeans,
} from '../components/temperature/m3Data';

const model = MODEL_BY_KEY.m3;

const HOW_IT_WORKS = [
  'IMD measured temperature on a 1-degree grid across India every month since 1951.',
  'The model learned how each square’s temperature moves with CO₂ in the air, El Niño and the season.',
  'Holding CO₂ at its 1951 level shows the natural part; the rest is the warming the model links to CO₂.',
  'It was tested on years it never saw, and on regions held out of training, before it could be served.',
];

const CANNOT = [
  'It does not forecast a particular month’s weather: single months swing about ±1 °C with weather.',
  'It does not know about local changes such as cities, irrigation or air pollution.',
  'CO₂ above the highest level in its training data is a rough what-if, and it says so.',
];

const EMPTY = { year: '', month: '5', co2_ppm: '', nino_lag1: '0', nino_lag3: '0', nino_lag6: '0', nino_prev12_mean: '0' };

/** The measured CO₂ and El Niño for a real year and month, as form text; null for other years. */
function measuredFor(grid, year, month) {
  const m = grid?.monthByKey.get(`${Number(year)}-${Number(month)}`);
  if (!m) return null;
  return { co2_ppm: String(m.co2_ppm), ...Object.fromEntries(NINO_KEYS.map((k) => [k, String(m[k])])) };
}

export default function IndiaTemperatureTab() {
  const { health } = useOutletContext();
  const [grid, setGrid] = useState(null);
  const [gridError, setGridError] = useState('');
  const [place, setPlace] = useState(null);
  const [values, setValues] = useState(EMPTY);
  const [filledNote, setFilledNote] = useState('');

  const [busy, setBusy] = useState(false);
  const [request, setRequest] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [split, setSplit] = useState(null);
  const [splitError, setSplitError] = useState('');
  const [resultPlace, setResultPlace] = useState(null);

  const [history, setHistory] = useState(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const [future, setFuture] = useState(null);
  const [futureBusy, setFutureBusy] = useState(false);
  const [futureError, setFutureError] = useState('');

  const [mapView, setMapView] = useState('warming');
  const [mapModel, setMapModel] = useState(null);
  const [mapLoading, setMapLoading] = useState(false);

  // 1. load the grid file; start with Delhi, May of the last measured year
  useEffect(() => {
    const controller = new AbortController();
    loadGrid(controller.signal)
      .then((g) => {
        setGrid(g);
        setPlace(g.places.find((p) => p.name === 'Delhi') || g.places[0] || null);
        setValues({ ...EMPTY, year: String(g.lastYear), ...measuredFor(g, g.lastYear, 5) });
        setFilledNote(`Filled with the measured CO₂ and El Niño for May ${g.lastYear}.`);
      })
      .catch((e) => e.name !== 'AbortError' && setGridError(e.message));
    return () => controller.abort();
  }, []);

  // 2. every year for the chosen square (one not-logged call of ~900 rows)
  useEffect(() => {
    if (!grid || !place) return undefined;
    const controller = new AbortController();
    const square = { lat: place.lat, lon: place.lon };
    const rows = measuredRows(grid, square, grid.years);
    setHistory(null);
    setFuture(null);
    setHistoryError('');
    setHistoryLoading(true);
    postM3Split(rows, grid.natural_co2_ppm, controller.signal)
      .then((s) =>
        setHistory({
          withCo2: yearlyMeans(rows, s.with_co2),
          natural: yearlyMeans(rows, s.natural),
          servedModel: s.served_model,
          servedVersion: s.served_version,
        })
      )
      .catch((e) => e.name !== 'AbortError' && setHistoryError(e.message))
      .finally(() => !controller.signal.aborted && setHistoryLoading(false));
    return () => controller.abort();
  }, [grid, place]);

  const changeValues = (next) => {
    const moved = next.year !== values.year || next.month !== values.month;
    if (moved && grid) {
      const real = measuredFor(grid, next.year, next.month);
      if (real) {
        setValues({ ...next, ...real });
        setFilledNote(`Filled with the measured CO₂ and El Niño for ${MONTHS[Number(next.month) - 1]} ${next.year}.`);
        return;
      }
      setFilledNote(
        Number(next.year) > grid.lastYear
          ? `A future year: type the CO₂ you expect (${grid.lastYear} was ${grid.lastCo2.toFixed(1)} ppm). El Niño stays as typed.`
          : ''
      );
    }
    setValues(next);
  };

  const predict = async (form) => {
    if (!place) return;
    const body = { lat: place.lat, lon: place.lon, ...form };
    setBusy(true);
    setError('');
    setSplitError('');
    try {
      const answer = await postIndiaTemperature(body);        // a real user request (logged)
      setResult(answer);
      setRequest(body);
      setResultPlace(place);
      try {
        setSplit(await postM3Split([body], grid.natural_co2_ppm));                      // not logged
      } catch (e) {
        setSplit(null);
        setSplitError(e.message);
      }
      // the same what-if for every square of India, for the map (not logged)
      setMapLoading(true);
      try {
        const rows = grid.squares.map((s) => ({ ...form, lat: s.lat, lon: s.lon }));
        const m = await postM3Split(rows, grid.natural_co2_ppm);
        setMapModel({
          with: new Map(grid.squares.map((s, i) => [s.cell, m.with_co2[i]])),
          co2: new Map(grid.squares.map((s, i) => [s.cell, m.co2_part[i]])),
          request: body,
        });
        setMapView('model');
      } catch {
        setMapModel(null);
      } finally {
        setMapLoading(false);
      }
    } catch (e) {
      setResult(null);
      setSplit(null);
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const runFuture = async (rows) => {
    setFutureBusy(true);
    setFutureError('');
    try {
      const s = await postM3Split(rows, grid.natural_co2_ppm);                        // not logged
      const means = yearlyMeans(rows, s.with_co2);
      const years = [...means.keys()].sort((a, b) => a - b);
      setFuture({
        years,
        withCo2: years.map((y) => means.get(y)),
        trainedMax: s.trained_co2_ppm_max,
        beyond: rows.some((r) => r.co2_ppm > s.trained_co2_ppm_max),
      });
    } catch (e) {
      setFuture(null);
      setFutureError(e.message);
    } finally {
      setFutureBusy(false);
    }
  };

  const selectSquare = (s) =>
    setPlace({ name: `Grid square ${s.cell}`, lat: s.lat, lon: s.lon, cell: s.cell, own_square: true, custom: true });

  // map views
  const warming = useMemo(() => (grid ? measuredWarming(grid) : null), [grid]);
  const measuredYear = request && grid && request.year <= grid.lastYear ? request.year : grid?.lastYear;
  const measuredYearValues = useMemo(() => {
    if (!grid) return null;
    const i = grid.yearIndex.get(measuredYear);
    return new Map(grid.squares.map((s) => [s.cell, grid.measured[s.cell]?.[i] ?? null]));
  }, [grid, measuredYear]);
  const mr = mapModel?.request;
  const views = grid
    ? [
        { key: 'warming', label: 'Measured warming', values: warming.values,
          caption: `${warming.label} (IMD). Grey: squares with too few complete years.` },
        { key: 'measured', label: `Measured ${measuredYear}`, values: measuredYearValues,
          caption: `Measured yearly average for ${measuredYear} (IMD), °C compared with each square’s 1961–1990 normal.` },
        { key: 'model', label: 'Your what-if', values: mapModel?.with || null,
          caption: mr
            ? `The model for ${MONTHS[mr.month - 1]} ${mr.year} with CO₂ at ${mr.co2_ppm} ppm and the same El Niño everywhere.`
            : 'Make a prediction above to see it for every square of India.' },
        { key: 'co2', label: 'CO₂’s part', values: mapModel?.co2 || null,
          caption: mr
            ? `CO₂’s part of that what-if: the model with ${mr.co2_ppm} ppm minus the model with 1951’s ${grid.natural_co2_ppm.toFixed(0)} ppm.`
            : 'Make a prediction above to see where CO₂ adds the most warming.' },
      ]
    : [];

  return (
    <div className="reveal-soft">
      <ModelHeader
        model={model}
        healthEntry={health?.models?.m3}
        prediction={result}
        mood="river"
        doodle={<SunHillsDoodle className="hidden md:block w-28 h-20" stroke="var(--cream)" />}
      />
      <WaveDivider preset="river-to-cream" />

      <SectionBand mood="cream" innerClassName="py-12 sm:py-16 space-y-16">
        {gridError && <p className="text-sm font-medium text-alert-error">{gridError}</p>}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-start">
          <div className="lg:col-span-7 space-y-8">
            <div>
              <h2 className="font-serif text-3xl text-forest font-semibold">How much warmer is it?</h2>
              <p className="mt-2 text-soil max-w-xl">
                Pick a place, a month and a year. Real years use the measured CO₂ and El Niño; for a future year, type the CO₂
                you expect.
              </p>
            </div>
            <PlacePicker grid={grid} place={place} onPlace={setPlace} />
            <TempForm values={values} onChange={changeValues} onSubmit={predict} busy={busy} disabled={!grid || !place}
              filledNote={filledNote} />
          </div>
          <div className="lg:col-span-5 lg:pl-8 lg:border-l lg:border-earth/15">
            <TempResult request={request} result={result} split={split} error={error} splitError={splitError}
              placeName={resultPlace?.name} />
          </div>
        </div>

        {grid && (
          <div>
            <h2 className="font-serif text-3xl text-forest font-semibold">Every part of India</h2>
            <p className="mt-2 mb-6 text-soil max-w-3xl">
              Each square is one degree of latitude and longitude. Start with what was measured; after a prediction, see your
              what-if and CO₂’s part everywhere. Click a square to choose it.
            </p>
            <IndiaTempMap grid={grid} views={views} view={mapView} onView={setMapView} selectedCell={place?.cell}
              onSelectSquare={selectSquare} loading={mapLoading} />
          </div>
        )}

        <TempHistoryChart grid={grid} place={place} history={history} loading={historyLoading} error={historyError}
          future={future} selectedYear={request?.year} />

        <TempFuturePath grid={grid} place={place} onRun={runFuture} busy={futureBusy} error={futureError} />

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
            <p className="mt-6 text-xs font-mono text-river">{model.endpoint} · chart and map: POST /m3/split</p>
          </div>
        </div>

        <DemoTrafficSection model={model} send={postIndiaTemperature} />
      </SectionBand>
      <WaveDivider preset="cream-to-soil" />
    </div>
  );
}
