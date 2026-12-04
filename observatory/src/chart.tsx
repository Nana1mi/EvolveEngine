import { useEffect, useRef } from 'react'
import { init, use, type EChartsCoreOption } from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { Activity, ChartNoAxesCombined } from 'lucide-react'
import {
  axisList, compact, confirmedYValue, has, metricList, reference, short, tierLabel, xformat, xvalue, yformat, yvalue,
  type Axis, type ContextPoint, type Metric, type Point,
} from './model'

use([BarChart, LineChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, MarkLineComponent, SVGRenderer])

export function Curve({ points, selected, metric, axis, scene, onSelect, delivered, infrastructure }: {
  points: Point[]; selected?: string; metric: Metric; axis: Axis; scene: string;
  onSelect: (id: string) => void; delivered?: string; infrastructure: { x: number; label: string; tone?: 'protocol' | 'infra' }[];
}) {
  const container = useRef<HTMLDivElement>(null)
  const selection = useRef(onSelect)
  selection.current = onSelect
  const config = metricList.find(m => m.key === metric)!
  const data = points.flatMap(p => {
    const x = xvalue(p, axis), y = yvalue(p, metric, scene)
    return has(x) && has(y) ? [{ x, y, p }] : []
  }).sort((a, b) => a.x - b.x || a.p.index - b.p.index)
  const count = data.length
  const boundedInfra = count ? infrastructure.filter(m => m.x >= data[0].x && m.x <= data.at(-1)!.x) : []
  const infraRevision = JSON.stringify(boundedInfra)
  const revision = JSON.stringify(data.map(({ x, y, p }) => [
    x, y, p.id, p.iteration, p.index, p.pair, p.provisional, p.certification_tier, p.is_regression,
    p.confirmed_aggregate, p.source_run, reference(p, metric, scene),
  ]))

  useEffect(() => {
    if (!container.current || count === 0) return
    const chart = init(container.current, undefined, { renderer: 'svg' })
    const dotColor = (p: Point) => {
      if (p.certification_tier === 'nominated') return '#f5c451'
      if (p.certification_tier === 'confirmed') return '#3dd68c'
      if (p.is_regression) return '#1a2333'
      return '#5ba8c7'
    }
    const dotBorder = (p: Point) => {
      if (p.id === selected) return '#ffffff'
      if (p.certification_tier === 'nominated') return '#ffe89e'
      if (p.certification_tier === 'confirmed') return '#a7f3d0'
      if (p.is_regression) return '#b86b82'
      return '#101c2b'
    }
    const marks = data.map(({ x, y, p }) => ({
      name: p.id,
      value: [x, y],
      symbolSize: p.id === selected ? 16 : p.certification_tier === 'nominated' || p.id === delivered ? 13 : p.certification_tier === 'confirmed' ? 11 : p.is_regression ? 8 : 9,
      itemStyle: {
        color: dotColor(p),
        borderColor: dotBorder(p),
        borderWidth: p.id === selected ? 2.5 : p.certification_tier === 'nominated' || p.is_regression ? 1.8 : 1.2,
      },
      label: p.id === selected ? {
        show: true, position: 'top', formatter: `E${p.iteration}`, color: '#defdf7', fontSize: 11,
        padding: [4, 8], backgroundColor: '#193b42', borderRadius: 5, distance: 9,
      } : undefined,
    }))
    const better = (a: number, b: number) => config.high ? Math.max(a, b) : Math.min(a, b)
    let obsBest = config.high ? -Infinity : Infinity
    const observedLine: [number, number][] = []
    for (const { x, y, p } of data) {
      if (!p.is_regression) {
        obsBest = better(obsBest, y)
      }
      if (Number.isFinite(obsBest)) {
        observedLine.push([x, obsBest])
      }
    }

    const base = data.flatMap(({ x, p }) => { const r = reference(p, metric, scene); return has(r) ? [[x, r]] : [] })
    const initRef = base.length ? base[0][1] : undefined
    let confBest = has(initRef) ? initRef : (config.high ? -Infinity : Infinity)
    const confirmedLine: [number, number][] = []
    for (const { x, p } of data) {
      const cy = confirmedYValue(p, metric, scene)
      if (has(cy)) {
        confBest = better(confBest, cy)
      }
      if (Number.isFinite(confBest)) {
        confirmedLine.push([x, confBest])
      }
    }
    const same = count === 1 || data.at(-1)?.x === data[0].x
    const opt: EChartsCoreOption = {
      animation: false,
      grid: { left: 66, right: 24, top: 27, bottom: 54 },
      xAxis: {
        type: 'value', name: axisList.find(a => a.key === axis)!.label, nameLocation: 'center', nameGap: 36,
        nameTextStyle: { color: '#92a2b8', fontSize: 11 },
        min: ({ min }: { min: number }) => same ? Math.max(0, min - Math.max(1, min * .1)) : Math.max(0, min - (data.at(-1)!.x - min) * .085),
        max: ({ max }: { max: number }) => same ? max + Math.max(1, max * .1) : max + (max - data[0].x) * .085,
        minInterval: ['index', 'iteration', 'session'].includes(axis) ? 1 : undefined,
        axisLabel: { color: '#8d9ab0', formatter: (v: number) => xformat(v, axis), hideOverlap: true },
        axisLine: { lineStyle: { color: '#28364a' } },
        axisTick: { show: false },
        splitLine: { show: true, lineStyle: { color: '#192438' } },
      },
      yAxis: {
        type: 'value', scale: true, splitNumber: 5,
        axisLabel: { color: '#8d9ab0', formatter: (v: number) => yformat(v, config.unit) },
        splitLine: { lineStyle: { color: '#233045', type: 'dashed' } },
        axisTick: { show: false }, axisLine: { show: false },
      },
      tooltip: {
        trigger: 'item', confine: true, appendTo: container.current,
        backgroundColor: '#0e1928', borderColor: '#314962', textStyle: { color: '#ecf4ff', fontSize: 12 },
        formatter: (params: { name: string; value: number[] }) => {
          const p = data.find(d => d.p.id === params.name)?.p
          if (!p) return ''
          const runMeta = p.source_run ? `<br>Run: ${p.source_run}${p.recorded_scoring ? ` · ${p.recorded_scoring.replace('workbuddy-agent-serving-', '')}` : ''}` : ''
          const tierTxt = p.is_regression ? '跌穿地板 (Regression)' : tierLabel[p.certification_tier ?? 'provisional']
          return `<b>Engine E${p.iteration}</b> · ${short(p.engine)}<br><b>${tierTxt}</b><br>${yformat(params.value[1], config.unit)} · ${xformat(params.value[0], axis)}${runMeta}<br>Paired measurement #${p.pair ?? '—'} · Click to inspect diff & trace`
        },
      },
      series: [
        {
          type: 'line', name: 'Paired E0',
          data: same && base.length ? [[Math.max(0, base[0][0] - Math.max(1, base[0][0] * .1)), base[0][1]], [base[0][0] + Math.max(1, base[0][0] * .1), base[0][1]]] : base,
          symbol: 'none', silent: true, z: 1, lineStyle: { color: '#b1a1e3', width: 1, type: 'dashed' },
        },
        {
          type: 'line', name: 'Observed best', data: observedLine, silent: true, step: 'end', symbol: 'none', z: 2,
          lineStyle: { color: '#5ba8c7', width: 1.8, type: 'dashed' },
        },
        {
          type: 'line', name: 'Confirmed best', data: confirmedLine, silent: true, step: 'end', symbol: 'none', z: 3,
          lineStyle: { color: '#3dd68c', width: 2.6 },
          areaStyle: { color: { type: 'linear', x: 0, y: 0, x2: 0, y2: 1, colorStops: [{ offset: 0, color: 'rgba(61,214,140,.18)' }, { offset: 1, color: 'rgba(61,214,140,0)' }] } },
        },
        {
          type: 'scatter', name: 'Measured', data: marks, z: 5, emphasis: { scale: 1.28 },
          markLine: {
            silent: true, symbol: 'none',
            data: boundedInfra.map(m => ({
              name: m.label,
              xAxis: m.x,
              lineStyle: { color: m.tone === 'protocol' ? '#f5b864' : '#c6a6ff', type: 'dashed', width: m.tone === 'protocol' ? 1.5 : 1 },
              label: {
                show: true, position: 'insideEndTop',
                color: m.tone === 'protocol' ? '#ffe0a8' : '#dccbff',
                backgroundColor: m.tone === 'protocol' ? 'rgba(64,44,14,.82)' : 'rgba(34,24,56,.75)',
                padding: [2, 6], borderRadius: 4, fontSize: 10,
                formatter: '{b}',
              },
            })),
          },
        },
      ],
    }
    chart.setOption(opt)
    chart.on('click', 'series.scatter', (e) => { if (e.name) selection.current(e.name) })
    const resize = new ResizeObserver(() => chart.resize())
    resize.observe(container.current)
    return () => { resize.disconnect(); chart.dispose() }
  }, [revision, count, metric, axis, scene, selected, delivered, infraRevision])

  if (!count) return <div className="curve-empty"><ChartNoAxesCombined size={34} /><strong>No comparable measurements</strong><span>Unavailable values are not plotted as zero.</span></div>
  return <div ref={container} className="curve" role="img" aria-label={`Evolution performance graph: ${config.label}. ${count} plotted measurements.`} />
}

export function ContextGrowthChart({ points }: { points: ContextPoint[] }) {
  const container = useRef<HTMLDivElement>(null)
  const revision = JSON.stringify(points.map(p => [p.index, p.input_tokens, p.cache_hit_tokens, p.cache_miss_tokens, p.reasoning_tokens]))

  useEffect(() => {
    if (!container.current || !points.length) return
    const chart = init(container.current, undefined, { renderer: 'svg' })
    const xs = points.map(p => `#${p.index}`)
    const hits = points.map(p => p.cache_hit_tokens ?? 0)
    const misses = points.map(p => p.cache_miss_tokens ?? (has(p.input_tokens) && !has(p.cache_hit_tokens) ? p.input_tokens : 0))
    const reasoning = points.map(p => p.reasoning_tokens ?? 0)
    const hitRate = points.map(p => has(p.cache_hit_rate) ? Number((p.cache_hit_rate * 100).toFixed(1)) : null)

    const opt: EChartsCoreOption = {
      animation: false,
      grid: { left: 60, right: 52, top: 38, bottom: 42 },
      legend: { top: 4, textStyle: { color: '#a5b7cb', fontSize: 11 } },
      tooltip: {
        trigger: 'axis', confine: true, backgroundColor: '#0e1928', borderColor: '#314962',
        textStyle: { color: '#ecf4ff', fontSize: 11 },
      },
      xAxis: {
        type: 'category', data: xs,
        axisLabel: { color: '#8d9ab0', fontSize: 10 },
        axisLine: { lineStyle: { color: '#28364a' } },
      },
      yAxis: [
        {
          type: 'value', name: 'Tokens', nameTextStyle: { color: '#8d9ab0', fontSize: 10 },
          axisLabel: { color: '#8d9ab0', formatter: (v: number) => compact(v) },
          splitLine: { lineStyle: { color: '#1e2c40', type: 'dashed' } },
        },
        {
          type: 'value', name: 'Cache %', min: 0, max: 100,
          nameTextStyle: { color: '#8d9ab0', fontSize: 10 },
          axisLabel: { color: '#8d9ab0', formatter: (v: number) => `${v}%` },
          splitLine: { show: false },
        },
      ],
      series: [
        { name: 'Cache Hit', type: 'bar', stack: 'ctx', data: hits, itemStyle: { color: '#3bc9b4' } },
        { name: 'Cache Miss', type: 'bar', stack: 'ctx', data: misses, itemStyle: { color: '#e8b36b' } },
        { name: 'Reasoning Out', type: 'line', data: reasoning, smooth: true, symbol: 'none', lineStyle: { color: '#b79cff', width: 1.5 } },
        { name: 'Cache Hit Rate', type: 'line', yAxisIndex: 1, data: hitRate, smooth: true, symbol: 'circle', symbolSize: 4, lineStyle: { color: '#70b7ff', width: 1.5, type: 'dashed' }, itemStyle: { color: '#70b7ff' } },
      ],
    }
    chart.setOption(opt)
    const resize = new ResizeObserver(() => chart.resize())
    resize.observe(container.current)
    return () => { resize.disconnect(); chart.dispose() }
  }, [revision, points.length])

  if (!points.length) {
    return <div className="curve-empty"><ChartNoAxesCombined size={30} /><strong>No model requests recorded</strong><span>Context growth appears as DeepSeek turns settle.</span></div>
  }
  return <div ref={container} className="curve context-chart" role="img" aria-label="Context growth and prefix cache hit chart" />
}

export function CurveLegend() {
  return (
    <div className="legend">
      <span><i className="confirmed-line" />Confirmed best (认证曲线)</span>
      <span><i className="observed-line" />Observed best (观测前沿)</span>
      <span><i className="dash-line" />Paired E0</span>
      <span><i className="dot dot-gray" />灰色：未评测</span>
      <span><i className="dot dot-blue" />蓝色：Pair 1 暂定</span>
      <span><i className="dot dot-green" />绿色：正式认证</span>
      <span><i className="dot dot-gold" />金色：提名通过</span>
      <span><Activity size={14} />Development only</span>
    </div>
  )
}
