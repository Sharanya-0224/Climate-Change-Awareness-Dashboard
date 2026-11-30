import React from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import ModelPageStub from '../components/common/ModelPageStub';
import WaveDivider from '../components/common/WaveDivider';
import { SunHillsDoodle } from '../components/common/Doodles';

export default function IndiaTemperatureTab() {
  const { health } = useOutletContext();
  return (
    <>
      <ModelPageStub
        model={MODEL_BY_KEY.m3}
        healthEntry={health?.models?.m3}
        headerMood="rust"
        wavePreset="terracotta-to-sage"
        doodle={<SunHillsDoodle className="w-32 h-24" />}
      />
      <WaveDivider preset="cream-to-soil" />
    </>
  );
}
