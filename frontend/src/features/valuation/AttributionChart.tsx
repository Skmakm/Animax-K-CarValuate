import { Bar, BarChart, CartesianGrid, Cell, XAxis, YAxis } from 'recharts'
import { axisTicks } from '@/lib/chart'
import { formatPercent } from '@/lib/format'
import type { Attribution } from '@/lib/types'

const BAR_COLORS = ['#1b6df5', '#338cff', '#59adff', '#8ecbff', '#bcdfff']

function prettifyFeature(feature: string): string {
  return feature
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
}

interface AttributionChartProps {
  attributions: Attribution[]
}

export function AttributionChart({ attributions }: AttributionChartProps) {
  const data = attributions.map((attribution) => ({
    name: prettifyFeature(attribution.feature),
    impact: attribution.impact,
  }))
  const height = data.length * 44 + 32
  const ticks = axisTicks(Math.max(0, ...data.map((entry) => entry.impact)))

  return (
    <div
      className="w-full overflow-x-auto text-slate-600 dark:text-slate-300"
      data-testid="attribution-chart"
    >
      <ul className="sr-only">
        {data.map((entry) => (
          <li key={entry.name}>
            {entry.name}: {formatPercent(entry.impact)}
          </li>
        ))}
      </ul>
      <BarChart
        width={520}
        height={height}
        data={data}
        layout="vertical"
        margin={{ top: 0, right: 32, bottom: 0, left: 8 }}
        barCategoryGap="25%"
      >
        <CartesianGrid
          horizontal={false}
          stroke="#94a3b8"
          strokeOpacity={0.25}
        />
        <XAxis
          type="number"
          domain={[0, ticks[ticks.length - 1]]}
          ticks={ticks}
          interval={0}
          tickFormatter={(value) => `${value}%`}
          tick={{ fontSize: 12, fill: '#94a3b8' }}
          axisLine={false}
          tickLine={false}
          allowDecimals={false}
        />
        <YAxis
          type="category"
          dataKey="name"
          width={150}
          tick={{ fontSize: 12, fill: 'currentColor' }}
          axisLine={false}
          tickLine={false}
        />
        <Bar dataKey="impact" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {data.map((entry, index) => (
            <Cell
              key={entry.name}
              fill={BAR_COLORS[index % BAR_COLORS.length]}
            />
          ))}
        </Bar>
      </BarChart>
    </div>
  )
}
