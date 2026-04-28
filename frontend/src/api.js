import axios from 'axios'

const base = axios.create({ baseURL: '/api' })

export const getHealth = () => base.get('/health')
export const getTasks = (status) => base.get('/tasks', { params: status ? { status } : {} })
export const updateTaskStatus = (id, status) => base.patch(`/tasks/${id}/status`, { status })
export const deleteTask = (id) => base.delete(`/tasks/${id}`)
export const ingestFile = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return base.post('/ingest', fd)
}
export const getPlan = (mode) => base.post('/plan', { mode })
export const searchTasks = (q, top_k = 5) => base.get('/search', { params: { q, top_k } })
export const getInteractions = (limit = 20) => base.get('/interactions', { params: { limit } })
