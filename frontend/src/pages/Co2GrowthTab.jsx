import React from 'react';
import { useOutletContext } from 'react-router-dom';
import { MODEL_BY_KEY } from '../config/models';
import ModelPageStub from '../components/common/ModelPageStub';
import WaveDivider from '../components/common/WaveDivider';
import { MonsteraBlobDoodle } from '../components/common/Doodles';

export default function Co2GrowthTab() {
  const { health } = useOutletContext();
  return (
    <>
      <ModelPageStub
        model={MODEL_BY_KEY.m2}
        healthEntry={health?.models?.m2}
        headerMood="deep-teal"
        wavePreset="teal-to-cream"
        doodle={<MonsteraBlobDoodle className="w-28 h-28" />}
      />
      <WaveDivider preset="cream-to-soil" />
    </>
  );
}
