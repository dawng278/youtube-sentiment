import React, { useState, useEffect } from 'react'
import axios from 'axios'
import { 
  BarChart3, MessageSquare, Search, TrendingUp, AlertCircle, 
  Smile, Frown, HelpCircle, ArrowRight, Share2, User
} from 'lucide-react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement,
  PointElement,
  LineElement,
  Filler
} from 'chart.js'
import { Pie, Bar } from 'react-chartjs-2'

// Register ChartJS
ChartJS.register(
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement,
  PointElement,
  LineElement,
  Filler
)

interface CommentResult {
  author: string
  text: string
  sentiment: string
  score: number
}

interface AnalysisSummary {
  total: number
  positive: number
  negative: number
  neutral: number
  positive_percent: number
}

interface AnalysisResponse {
  video_id: string
  results: CommentResult[]
  summary: AnalysisSummary
}

export default function App() {
  const [url, setUrl] = useState('')
  const [loading, setLoading] = useState(false)
  const [data, setData] = useState<AnalysisResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [modelMetrics, setModelMetrics] = useState<any[]>([])

  useEffect(() => {
    // Fetch initial model comparison metrics
    axios.get('http://localhost:8000/metrics')
      .then(res => setModelMetrics(res.data))
      .catch(err => console.error("Error loading metrics:", err))
  }, [])

  const handleAnalyze = async () => {
    if (!url) {
      setError('Vui lòng nhập đường link YouTube')
      return
    }
    
    setLoading(true)
    setError(null)
    
    try {
      // Assuming backend is running on 8000
      const response = await axios.post('http://localhost:8000/analyze', {
        video_url: url,
        max_comments: 50
      })
      setData(response.data)
    } catch (err: any) {
      console.error(err)
      setError(err.response?.data?.detail || 'Có lỗi xảy ra khi phân tích. Hãy chắc chắn backend đang chạy.')
    } finally {
      setLoading(false)
    }
  }

  const sentimentData = {
    labels: ['Tích cực', 'Tiêu cực', 'Trung lập'],
    datasets: [
      {
        data: data ? [data.summary.positive, data.summary.negative, data.summary.neutral] : [0, 0, 0],
        backgroundColor: [
          'rgba(16, 185, 129, 0.6)',
          'rgba(239, 68, 68, 0.6)',
          'rgba(148, 163, 184, 0.6)',
        ],
        borderColor: [
          '#10b981',
          '#ef4444',
          '#94a3b8',
        ],
        borderWidth: 2,
      },
    ],
  }

  const chartOptions = {
    responsive: true,
    plugins: {
      legend: {
        position: 'bottom' as const,
        labels: { color: '#e2e8h' }
      }
    },
    maintainAspectRatio: false
  }

  return (
    <div className="container">
      <motion.header 
        className="header"
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <h1>SENTI-YOUTUBE AI</h1>
        <p className="subtitle">Phân tích cảm xúc thời gian thực sử dụng BERT & YouTube API</p>
      </motion.header>

      <section className="search-section">
        <div style={{ display: 'flex', flex: 1, alignItems: 'center', position: 'relative' }}>
          <Search size={20} style={{ position: 'absolute', left: '1rem', color: '#64748b' }} />
          <input 
            type="text" 
            placeholder="Dán link Video YouTube tại đây... (VD: https://www.youtube.com/watch?v=...)" 
            className="input-field"
            style={{ paddingLeft: '3rem' }}
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleAnalyze()}
          />
        </div>
        <button 
          className="analyze-button"
          onClick={handleAnalyze}
          disabled={loading}
        >
          {loading ? 'Đang phân tích...' : 'Phân tích ngay'}
          <ArrowRight size={20} />
        </button>
      </section>

      {/* Model Comparison Section */}
      <motion.div 
        className="card" 
        style={{ marginBottom: '2rem' }}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
      >
        <h2 style={{ color: '#818cf8', display: 'flex', alignItems: 'center', gap: '0.8rem' }}>
          <TrendingUp /> So sánh Naive Bayes vs Logistic Regression (Training Dataset Results)
        </h2>
        <div style={{ overflowX: 'auto', marginTop: '1rem' }}>
          <table className="metrics-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ textAlign: 'left', background: 'rgba(255,255,255,0.05)' }}>
                <th style={{ padding: '1rem' }}>Algorithms</th>
                <th style={{ padding: '1rem' }}>Accuracy</th>
                <th style={{ padding: '1rem' }}>F1-Score</th>
                <th style={{ padding: '1rem' }}>Precision</th>
                <th style={{ padding: '1rem' }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {modelMetrics.map((m, idx) => (
                <tr key={idx} style={{ borderBottom: '1px solid var(--glass-border)' }}>
                  <td style={{ padding: '1rem', fontWeight: 600 }}>{m['Unnamed: 0'] || m['model']}</td>
                  <td style={{ padding: '1rem' }}>{(m['Accuracy']*100).toFixed(1)}%</td>
                  <td style={{ padding: '1rem' }}>{(m['F1-Score']*100).toFixed(1)}%</td>
                  <td style={{ padding: '1rem' }}>{(m['Precision']*100).toFixed(1)}%</td>
                  <td style={{ padding: '1rem' }}>
                    <span className={`sentiment-badge ${m['Accuracy'] > 0.7 ? 'positive' : 'neutral'}`}>
                      {m['Accuracy'] > 0.7 ? 'High Performance' : 'Medium Performance'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={{ marginTop: '1rem', color: '#94a3b8', fontSize: '0.85rem' }}>
           * Kết quả được tự động tổng hợp từ việc huấn luyện trên 10,000 mẫu comments thực tế từ `YT_Videos_Comments.csv` của dự án.
        </p>
      </motion.div>

      {error && (
        <motion.div 
          className="card" 
          style={{ borderColor: 'rgba(239, 68, 68, 0.3)', marginBottom: '2rem', display: 'flex', gap: '1rem', alignItems: 'center', color: '#ef4444' }}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
        >
          <AlertCircle size={24} />
          {error}
        </motion.div>
      )}

      {loading && (
        <div className="loading-container">
          <div className="spinner"></div>
          <p style={{ marginTop: '1.5rem', color: '#94a3b8' }}>
            Đang trích xuất bình luận và chạy mô hình BERT...
          </p>
        </div>
      )}

      {!loading && data && (
        <AnimatePresence>
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
          >
            <div className="dashboard-grid">
              <div className="card stat-card">
                <div className="stat-label">Tổng cộng</div>
                <div className="stat-value">{data.summary.total}</div>
                <div style={{ color: '#94a3b8', fontSize: '0.8rem' }}>Bình luận phân tích</div>
              </div>
              <div className="card stat-card">
                <div className="stat-label" style={{ color: '#10b981' }}>Cảm hứng</div>
                <div className="stat-value">{data.summary.positive_percent}%</div>
                <div style={{ color: '#94a3b8', fontSize: '0.8rem' }}>Phản hồi tích cực</div>
              </div>
              <div className="card stat-card">
                <div className="stat-label">Model Engine</div>
                <div className="stat-value" style={{ fontSize: '1.5rem' }}>DISTIL-BERT</div>
                <div style={{ color: '#94a3b8', fontSize: '0.8rem' }}>Transformer-based</div>
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '2rem', marginBottom: '3rem' }}>
              <div className="card">
                <h2><TrendingUp size={20} style={{ color: '#818cf8', marginRight: '0.5rem' }} /> Trạng thái cảm xúc</h2>
                <div className="chart-container">
                  <Pie data={sentimentData} options={chartOptions} />
                </div>
              </div>
              
              <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <h2>Thống kê chi tiết</h2>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '12px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <Smile style={{ color: '#10b981' }} /> Tích cực
                  </div>
                  <span style={{ fontWeight: 700 }}>{data.summary.positive}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '12px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <Frown style={{ color: '#ef4444' }} /> Tiêu cực
                  </div>
                  <span style={{ fontWeight: 700 }}>{data.summary.negative}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '12px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <HelpCircle style={{ color: '#94a3b8' }} /> Trung lập
                  </div>
                  <span style={{ fontWeight: 700 }}>{data.summary.neutral}</span>
                </div>
              </div>
            </div>

            <div className="comments-list">
              <div style={{ padding: '1.5rem', borderBottom: '1px solid var(--glass-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <h2 style={{ margin: 0 }}>Bình luận nổi bật</h2>
                <span style={{ color: '#94a3b8', fontSize: '0.9rem' }}>Đã phân tích 50 bình luận mới nhất</span>
              </div>
              
              {data.results.map((comment, index) => (
                <div key={index} className="comment-item">
                  <div style={{ width: '40px', height: '40px', background: 'rgba(255,255,255,0.1)', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 'bold' }}>
                    <User size={20} style={{ background: 'linear-gradient(135deg, #818cf8, #c084fc)', WebkitBackgroundClip: 'text', backgroundClip: 'text', WebkitTextFillColor: 'transparent' }} />
                  </div>
                  <div style={{ flex: 1 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
                      <span style={{ fontWeight: 600, color: '#f8fafc' }}>{comment.author}</span>
                      <span className={`sentiment-badge ${comment.sentiment === 'Tích cực' ? 'positive' : comment.sentiment === 'Tiêu cực' ? 'negative' : 'neutral'}`}>
                        {comment.sentiment}
                      </span>
                    </div>
                    <p style={{ color: '#cbd5e1', fontSize: '0.95rem' }}>{comment.text}</p>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        </AnimatePresence>
      )}

      {!data && !loading && (
        <div style={{ textAlign: 'center', padding: '4rem', opacity: 0.5 }}>
          <BarChart3 size={64} style={{ margin: '0 auto 1.5rem', display: 'block' }} />
          <h3>Chưa có dữ liệu phân tích</h3>
          <p>Nhập link video Youtube hợp lệ để bắt đầu khám phá cảm xúc cộng đồng.</p>
        </div>
      )}

      <footer style={{ marginTop: '5rem', padding: '2rem', borderTop: '1px solid var(--glass-border)', textAlign: 'center', color: '#64748b', fontSize: '0.85rem' }}>
        <p>&copy; 2026 YouTube Sentiment AI Platform. Developed for Advanced Coding Demonstration.</p>
        <div style={{ display: 'flex', justifyContent: 'center', gap: '1rem', marginTop: '1rem' }}>
           <Share2 size={18} />
           <span>Share Project</span>
        </div>
      </footer>
    </div>
  )
}
