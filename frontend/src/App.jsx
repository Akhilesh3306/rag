import React, { useState, useEffect, useRef } from 'react'
import {
  getTasks,
  updateTaskStatus,
  deleteTask,
  ingestFile,
  getPlan,
  searchTasks,
  getInteractions,
  getHealth,
} from './api'

// ---------------------------------------------------------------------------
// Shared UI primitives
// ---------------------------------------------------------------------------

function Spinner() {
  return (
    <div className="flex justify-center items-center py-12">
      <div className="w-10 h-10 border-4 border-indigo-500 border-t-transparent rounded-full animate-spin" />
    </div>
  )
}

function ErrorBanner({ message }) {
  if (!message) return null
  return (
    <div className="mb-4 px-4 py-3 bg-red-100 border border-red-400 text-red-800 rounded-lg text-sm">
      ⚠️ {message}
    </div>
  )
}

function StatusBadge({ status }) {
  const map = {
    pending: 'bg-yellow-100 text-yellow-800',
    in_progress: 'bg-blue-100 text-blue-800',
    done: 'bg-green-100 text-green-800',
  }
  const label = { pending: 'Pending', in_progress: 'In Progress', done: 'Done' }
  return (
    <span className={`px-2 py-0.5 rounded-full text-xs font-semibold ${map[status] || 'bg-gray-100 text-gray-700'}`}>
      {label[status] || status}
    </span>
  )
}

// ---------------------------------------------------------------------------
// Dashboard view
// ---------------------------------------------------------------------------

function Dashboard() {
  const [tasks, setTasks] = useState([])
  const [mode, setMode] = useState('plan')
  const [plan, setPlan] = useState(null)
  const [loading, setLoading] = useState(true)
  const [planLoading, setPlanLoading] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState(null)

  useEffect(() => {
    Promise.all([getTasks(), getHealth()])
      .then(([tr, hr]) => {
        setTasks(tr.data)
        setHealth(hr.data)
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const handleGeneratePlan = async () => {
    setPlanLoading(true)
    setError('')
    try {
      const res = await getPlan(mode)
      setPlan(res.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setPlanLoading(false)
    }
  }

  const total = tasks.length
  const pending = tasks.filter((t) => t.status === 'pending').length
  const done = tasks.filter((t) => t.status === 'done').length

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Dashboard</h2>
      <ErrorBanner message={error} />

      {/* Health indicator */}
      {health && (
        <div className="mb-6 flex gap-3 text-xs">
          <span className={`px-2 py-1 rounded-full font-medium ${health.db === 'connected' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>
            DB: {health.db}
          </span>
          <span className={`px-2 py-1 rounded-full font-medium ${health.chroma === 'connected' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>
            ChromaDB: {health.chroma}
          </span>
        </div>
      )}

      {/* Metric cards */}
      {loading ? <Spinner /> : (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
          {[
            { label: 'Total Tasks', value: total, color: 'bg-indigo-50 text-indigo-700' },
            { label: 'Pending', value: pending, color: 'bg-yellow-50 text-yellow-700' },
            { label: 'Done', value: done, color: 'bg-green-50 text-green-700' },
            { label: 'In Progress', value: total - pending - done, color: 'bg-blue-50 text-blue-700' },
          ].map((c) => (
            <div key={c.label} className={`rounded-xl p-5 ${c.color} shadow-sm`}>
              <p className="text-3xl font-bold">{c.value}</p>
              <p className="text-sm mt-1 font-medium opacity-80">{c.label}</p>
            </div>
          ))}
        </div>
      )}

      {/* Plan generator */}
      <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-6 mb-6">
        <h3 className="text-lg font-semibold text-gray-700 mb-4">Generate Daily Plan</h3>
        <div className="flex flex-wrap gap-3 mb-4">
          {['focus', 'plan', 'review'].map((m) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`px-4 py-2 rounded-lg text-sm font-medium capitalize transition-colors ${
                mode === m
                  ? 'bg-indigo-600 text-white'
                  : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
              }`}
            >
              {m}
            </button>
          ))}
        </div>
        <button
          onClick={handleGeneratePlan}
          disabled={planLoading}
          className="px-5 py-2 bg-indigo-600 text-white rounded-lg text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 transition-colors"
        >
          {planLoading ? 'Generating…' : 'Generate Plan'}
        </button>
      </div>

      {/* Plan result */}
      {plan && (
        <div className="grid md:grid-cols-3 gap-4">
          <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-5">
            <h4 className="font-semibold text-indigo-700 mb-3">📋 Tasks</h4>
            <ul className="space-y-2">
              {plan.tasks.map((t, i) => (
                <li key={i} className="text-sm text-gray-700 flex gap-2">
                  <span className="text-indigo-400 mt-0.5">•</span>{t}
                </li>
              ))}
            </ul>
          </div>
          <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-5">
            <h4 className="font-semibold text-yellow-600 mb-3">🔔 Reminders</h4>
            <ul className="space-y-2">
              {plan.reminders.map((r, i) => (
                <li key={i} className="text-sm text-gray-700 flex gap-2">
                  <span className="text-yellow-400 mt-0.5">•</span>{r}
                </li>
              ))}
            </ul>
          </div>
          <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-5">
            <h4 className="font-semibold text-green-600 mb-3">💡 Tips</h4>
            <ul className="space-y-2">
              {plan.tips.map((t, i) => (
                <li key={i} className="text-sm text-gray-700 flex gap-2">
                  <span className="text-green-400 mt-0.5">•</span>{t}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Tasks view
// ---------------------------------------------------------------------------

function Tasks() {
  const [tasks, setTasks] = useState([])
  const [statusFilter, setStatusFilter] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = (filter) => {
    setLoading(true)
    setError('')
    getTasks(filter || undefined)
      .then((r) => setTasks(r.data))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => { load(statusFilter) }, [statusFilter])

  const handleStatusChange = async (id, newStatus) => {
    try {
      await updateTaskStatus(id, newStatus)
      setTasks((prev) =>
        prev.map((t) => (t.id === id ? { ...t, status: newStatus } : t))
      )
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    }
  }

  const handleDelete = async (id) => {
    if (!window.confirm('Delete this task?')) return
    try {
      await deleteTask(id)
      setTasks((prev) => prev.filter((t) => t.id !== id))
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    }
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Tasks</h2>
      <ErrorBanner message={error} />

      {/* Filter */}
      <div className="mb-4 flex items-center gap-3">
        <label className="text-sm font-medium text-gray-600">Filter by status:</label>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="border border-gray-200 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-400"
        >
          <option value="">All</option>
          <option value="pending">Pending</option>
          <option value="in_progress">In Progress</option>
          <option value="done">Done</option>
        </select>
      </div>

      {loading ? <Spinner /> : (
        <div className="bg-white rounded-xl shadow-sm border border-gray-100 overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-gray-50 border-b border-gray-100">
              <tr>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Title</th>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Status</th>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Created</th>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Actions</th>
              </tr>
            </thead>
            <tbody>
              {tasks.length === 0 ? (
                <tr>
                  <td colSpan={4} className="text-center py-10 text-gray-400">
                    No tasks found.
                  </td>
                </tr>
              ) : tasks.map((task) => (
                <tr key={task.id} className="border-b border-gray-50 hover:bg-gray-50 transition-colors">
                  <td className="px-4 py-3 text-gray-800 max-w-xs truncate" title={task.description}>
                    {task.description}
                  </td>
                  <td className="px-4 py-3">
                    <select
                      value={task.status}
                      onChange={(e) => handleStatusChange(task.id, e.target.value)}
                      className="border border-gray-200 rounded px-2 py-1 text-xs focus:outline-none focus:ring-1 focus:ring-indigo-400"
                    >
                      <option value="pending">Pending</option>
                      <option value="in_progress">In Progress</option>
                      <option value="done">Done</option>
                    </select>
                  </td>
                  <td className="px-4 py-3 text-gray-500 text-xs">
                    {task.created_at ? new Date(task.created_at).toLocaleDateString() : '—'}
                  </td>
                  <td className="px-4 py-3">
                    <button
                      onClick={() => handleDelete(task.id)}
                      className="text-red-500 hover:text-red-700 text-xs font-medium transition-colors"
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Ingest view
// ---------------------------------------------------------------------------

function Ingest() {
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const inputRef = useRef(null)

  const handleFile = async (file) => {
    if (!file) return
    setUploading(true)
    setError('')
    setResult(null)
    try {
      const res = await ingestFile(file)
      setResult(res.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setUploading(false)
    }
  }

  const onDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    handleFile(file)
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Ingest Document</h2>
      <ErrorBanner message={error} />

      {/* Drop zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        className={`border-2 border-dashed rounded-xl p-16 text-center cursor-pointer transition-colors ${
          dragging ? 'border-indigo-500 bg-indigo-50' : 'border-gray-300 hover:border-indigo-400 hover:bg-gray-50'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".txt,.pdf,.md"
          className="hidden"
          onChange={(e) => handleFile(e.target.files[0])}
        />
        {uploading ? (
          <div className="flex flex-col items-center gap-3">
            <div className="w-10 h-10 border-4 border-indigo-500 border-t-transparent rounded-full animate-spin" />
            <p className="text-gray-500 text-sm">Uploading and processing…</p>
          </div>
        ) : (
          <>
            <div className="text-5xl mb-4">📄</div>
            <p className="text-gray-600 font-medium">Drop a file here or click to browse</p>
            <p className="text-gray-400 text-sm mt-2">Supported: .txt, .pdf, .md</p>
          </>
        )}
      </div>

      {/* Result card */}
      {result && (
        <div className="mt-6 bg-green-50 border border-green-200 rounded-xl p-5">
          <h3 className="font-semibold text-green-700 mb-2">✅ Ingested successfully</h3>
          <div className="grid grid-cols-2 gap-3 text-sm">
            <div>
              <span className="text-gray-500">File:</span>{' '}
              <span className="font-medium text-gray-800">{result.file}</span>
            </div>
            <div>
              <span className="text-gray-500">Characters:</span>{' '}
              <span className="font-medium text-gray-800">{result.chars?.toLocaleString()}</span>
            </div>
            <div>
              <span className="text-gray-500">Tasks extracted:</span>{' '}
              <span className="font-medium text-gray-800">{result.tasks_extracted}</span>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Search view
// ---------------------------------------------------------------------------

function Search() {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [searched, setSearched] = useState(false)

  const handleSearch = async (e) => {
    e.preventDefault()
    if (!query.trim()) return
    setLoading(true)
    setError('')
    setSearched(true)
    try {
      const res = await searchTasks(query.trim(), 10)
      setResults(res.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }

  const scoreColor = (score) => {
    if (score >= 0.7) return 'bg-green-500'
    if (score >= 0.4) return 'bg-yellow-500'
    return 'bg-red-500'
  }

  const scoreLabel = (score) => {
    if (score >= 0.7) return 'text-green-700'
    if (score >= 0.4) return 'text-yellow-700'
    return 'text-red-700'
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Semantic Search</h2>
      <ErrorBanner message={error} />

      <form onSubmit={handleSearch} className="flex gap-3 mb-6">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search tasks by meaning…"
          className="flex-1 border border-gray-200 rounded-lg px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-400"
        />
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="px-5 py-2.5 bg-indigo-600 text-white rounded-lg text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 transition-colors"
        >
          {loading ? 'Searching…' : 'Search'}
        </button>
      </form>

      {loading && <Spinner />}

      {!loading && searched && results.length === 0 && (
        <p className="text-center text-gray-400 py-10">No results found.</p>
      )}

      <div className="space-y-3">
        {results.map((r) => {
          const pct = Math.round(r.score * 100)
          return (
            <div key={r.task_id} className="bg-white rounded-xl shadow-sm border border-gray-100 p-4">
              <p className="text-gray-800 text-sm mb-3">{r.description}</p>
              <div className="flex items-center gap-3">
                <div className="flex-1 bg-gray-100 rounded-full h-2">
                  <div
                    className={`h-2 rounded-full ${scoreColor(r.score)}`}
                    style={{ width: `${Math.max(pct, 4)}%` }}
                  />
                </div>
                <span className={`text-xs font-semibold w-10 text-right ${scoreLabel(r.score)}`}>
                  {pct}%
                </span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Activity Log view
// ---------------------------------------------------------------------------

function ActivityLog() {
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    getInteractions(50)
      .then((r) => setRecords(r.data))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const formatTime = (iso) => {
    if (!iso) return '—'
    try {
      return new Date(iso).toLocaleString()
    } catch {
      return iso
    }
  }

  return (
    <div>
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Activity Log</h2>
      <ErrorBanner message={error} />

      {loading ? <Spinner /> : (
        <div className="bg-white rounded-xl shadow-sm border border-gray-100 overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-gray-50 border-b border-gray-100">
              <tr>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Timestamp</th>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Action</th>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Details</th>
                <th className="text-left px-4 py-3 font-semibold text-gray-600">Outcome</th>
              </tr>
            </thead>
            <tbody>
              {records.length === 0 ? (
                <tr>
                  <td colSpan={4} className="text-center py-10 text-gray-400">
                    No activity yet.
                  </td>
                </tr>
              ) : records.map((r) => (
                <tr key={r.id} className="border-b border-gray-50 hover:bg-gray-50 transition-colors">
                  <td className="px-4 py-3 text-gray-500 text-xs whitespace-nowrap">
                    {formatTime(r.created_at)}
                  </td>
                  <td className="px-4 py-3 font-medium text-gray-700">{r.tool_name}</td>
                  <td className="px-4 py-3 text-gray-500 max-w-xs truncate text-xs" title={r.input_summary}>
                    {r.input_summary}
                  </td>
                  <td className="px-4 py-3">
                    <span className={`px-2 py-0.5 rounded-full text-xs font-semibold ${
                      r.outcome === 'success'
                        ? 'bg-green-100 text-green-700'
                        : 'bg-red-100 text-red-700'
                    }`}>
                      {r.outcome}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Sidebar + App shell
// ---------------------------------------------------------------------------

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: '🏠' },
  { id: 'tasks', label: 'Tasks', icon: '✅' },
  { id: 'ingest', label: 'Ingest', icon: '📤' },
  { id: 'search', label: 'Search', icon: '🔍' },
  { id: 'activity', label: 'Activity Log', icon: '📊' },
]

const VIEW_MAP = {
  dashboard: Dashboard,
  tasks: Tasks,
  ingest: Ingest,
  search: Search,
  activity: ActivityLog,
}

export default function App() {
  const [activeView, setActiveView] = useState('dashboard')
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const ActiveComponent = VIEW_MAP[activeView] || Dashboard

  return (
    <div className="flex h-screen bg-gray-50 font-sans">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-black bg-opacity-40 z-20 md:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed md:static z-30 h-full w-56 bg-indigo-900 text-white flex flex-col transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'
        }`}
      >
        {/* Logo */}
        <div className="px-5 py-5 border-b border-indigo-800">
          <h1 className="text-lg font-bold tracking-tight">🧠 Productivity</h1>
          <p className="text-indigo-300 text-xs mt-0.5">MCP Assistant</p>
        </div>

        {/* Nav */}
        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              onClick={() => { setActiveView(item.id); setSidebarOpen(false) }}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                activeView === item.id
                  ? 'bg-indigo-600 text-white'
                  : 'text-indigo-200 hover:bg-indigo-800 hover:text-white'
              }`}
            >
              <span>{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="px-5 py-4 border-t border-indigo-800 text-indigo-400 text-xs">
          v1.0.0
        </div>
      </aside>

      {/* Main content */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        {/* Top bar (mobile) */}
        <header className="md:hidden flex items-center gap-3 px-4 py-3 bg-white border-b border-gray-200">
          <button
            onClick={() => setSidebarOpen(true)}
            className="text-gray-600 hover:text-gray-900"
          >
            ☰
          </button>
          <span className="font-semibold text-gray-800">
            {NAV_ITEMS.find((n) => n.id === activeView)?.label}
          </span>
        </header>

        {/* Page */}
        <main className="flex-1 overflow-y-auto p-6 md:p-8">
          <ActiveComponent />
        </main>
      </div>
    </div>
  )
}
