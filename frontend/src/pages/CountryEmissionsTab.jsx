import React from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import ModelPageStub from '../components/common/ModelPageStub';
import WaveDivider from '../components/common/WaveDivider';

export default function CountryEmissionsTab() {
  const { health } = useOutletContext();
  return (
    <>
      <ModelPageStub
        model={MODEL_BY_KEY.m1}
        healthEntry={health?.models?.m1}
        headerMood="forest"
        wavePreset="forest-to-cream"
      />
      <WaveDivider preset="cream-to-soil" />
    </>
  );
}
