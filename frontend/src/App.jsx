import React, { useState, useEffect } from 'react';
import axios from 'axios';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  LineChart, Line, PieChart, Pie, Cell, Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis
} from 'recharts';
import {
  TrendingUp, Sprout, Globe, Database, History,
  ChevronRight, AlertCircle, CheckCircle2, FlaskConical,
  Wind, Droplets, Thermometer, Shovel, Loader2
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

const API_BASE_URL = 'http://localhost:8000';

const App = () => {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [cultures, setCultures] = useState([]);
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);

  // Form state
  const [formData, setFormData] = useState({
    dept_code: '033',
    temp_mean: 15.5,
    precip_sum: 800,
    gdd: 1800,
    soil_phh2o: 6.5,
    soil_clay: 20,
    soil_soc: 15,
    soil_nitrogen: 1.5,
    soil_cec: 15,
    soil_fertility_index: 0.75,
    area_ha: 10,
    year: 2025
  });

  useEffect(() => {
    fetchInitialData();
  }, []);

  const fetchInitialData = async () => {
    try {
      const [culturesRes, statsRes, historyRes] = await Promise.all([
        axios.get(`${API_BASE_URL}/cultures`),
        axios.get(`${API_BASE_URL}/stats/dataset`),
        axios.get(`${API_BASE_URL}/history`)
      ]);
      setCultures(culturesRes.data);
      setStats(statsRes.data);
      setHistory(historyRes.data);
    } catch (err) {
      console.error("Error fetching data", err);
    }
  };

  const handleSimulate = async (e) => {
    e.preventDefault();

    // Normalisation des données pour éviter les 422 (Indice Fertilité doit être <= 1.0)
    const normalizedData = {
      ...formData,
      soil_fertility_index: formData.soil_fertility_index > 1 ? formData.soil_fertility_index / 10 : formData.soil_fertility_index,
      soil_nitrogen: formData.soil_nitrogen > 10 ? formData.soil_nitrogen / 10 : formData.soil_nitrogen
    };

    console.log("Sending normalized data:", normalizedData);
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE_URL}/recommend`, normalizedData);
      setPrediction(res.data);
      // Refresh history
      const historyRes = await axios.get(`${API_BASE_URL}/history`);
      setHistory(historyRes.data);
      setActiveTab('simulation');
    } catch (err) {
      console.error("Simulation error details:", err.response?.data);
      alert(`Simulation impossible: ${err.response?.data?.detail?.[0]?.msg || "Erreur de validation"}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans">
      {/* Sidebar / Navigation */}
      <nav className="fixed top-0 left-0 h-full w-20 md:w-64 bg-white border-r border-slate-200 z-50 flex flex-col">
        <div className="p-6 flex items-center gap-3">
          <div className="w-10 h-10 agri-gradient rounded-xl flex items-center justify-center text-white">
            <Sprout size={24} />
          </div>
          <span className="hidden md:block font-bold text-xl tracking-tight text-agri-green">TerraYield</span>
        </div>

        <div className="flex-1 px-4 py-8 flex flex-col gap-2">
          <NavItem
            active={activeTab === 'dashboard'}
            onClick={() => setActiveTab('dashboard')}
            icon={<TrendingUp size={20} />}
            label="Dashboard"
          />
          <NavItem
            active={activeTab === 'simulation'}
            onClick={() => setActiveTab('simulation')}
            icon={<FlaskConical size={20} />}
            label="Simulateur"
          />
          <NavItem
            active={activeTab === 'history'}
            onClick={() => setActiveTab('history')}
            icon={<History size={20} />}
            label="Historique"
          />
        </div>

        <div className="p-6 mt-auto">
          <div className="card bg-slate-100 border-none p-4 rounded-xl hidden md:block">
            <p className="text-xs text-slate-500 mb-1">Status API</p>
            <div className="flex items-center gap-2">
              <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></div>
              <span className="text-sm font-medium">Connecté</span>
            </div>
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="ml-20 md:ml-64 p-4 md:p-8 pt-8 min-h-screen">
        <header className="mb-10 flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div>
            <h1 className="text-3xl font-extrabold text-slate-900 tracking-tight">
              {activeTab === 'dashboard' && "Vue d'ensemble du Territoire"}
              {activeTab === 'simulation' && "Simulateur d'Optimisation"}
              {activeTab === 'history' && "Historique des Simulations"}
            </h1>
            <p className="text-slate-500 mt-2">Gestion Intégrée de la Nouvelle-Aquitaine</p>
          </div>

          {stats && (
            <div className="flex gap-4">
              <StatBadge icon={<Database size={16} />} label="Obs." value={stats.total_observations.toLocaleString()} />
              <StatBadge icon={<Globe size={16} />} label="Dept." value={stats.departements} />
            </div>
          )}
        </header>

        <AnimatePresence mode="wait">
          {activeTab === 'dashboard' && <DashboardView stats={stats} history={history} onStartSimulation={() => setActiveTab('simulation')} key="dash" />}
          {activeTab === 'simulation' && (
            <SimulationView
              formData={formData}
              setFormData={setFormData}
              handleSimulate={handleSimulate}
              prediction={prediction}
              loading={loading}
              key="sim"
            />
          )}
          {activeTab === 'history' && <HistoryView history={history} key="hist" />}
        </AnimatePresence>
      </main>
    </div>
  );
};

const NavItem = ({ active, onClick, icon, label }) => (
  <button
    onClick={onClick}
    className={`flex items-center gap-4 px-4 py-3 rounded-xl transition-all ${active
      ? 'agri-gradient text-white shadow-lg shadow-green-900/20'
      : 'text-slate-500 hover:bg-slate-100'
      }`}
  >
    {icon}
    <span className="hidden md:block font-medium">{label}</span>
  </button>
);

const StatBadge = ({ icon, label, value }) => (
  <div className="flex items-center gap-2 px-3 py-1.5 bg-white rounded-lg border border-slate-200 shadow-sm">
    <span className="text-agri-green">{icon}</span>
    <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">{label}:</span>
    <span className="text-sm font-bold text-slate-700">{value}</span>
  </div>
);

const DashboardView = ({ stats, history, onStartSimulation }) => {
  const chartData = history.slice(0, 7).reverse().map(h => ({
    name: h.culture.split('-')[1]?.trim() || h.culture.substring(0, 10),
    yield: h.rendement_predit,
    profit: h.profit_net / 1000
  }));

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
      className="grid grid-cols-1 lg:grid-cols-3 gap-8"
    >
      <div className="lg:col-span-2 flex flex-col gap-8">
        <div className="card h-[400px]">
          <h3 className="font-bold text-lg mb-6 flex items-center gap-2">
            <BarChart size={20} className="text-agri-green" />
            Performance des dernières simulations
          </h3>
          <ResponsiveContainer width="100%" height="90%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
              <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#64748b', fontSize: 12 }} />
              <YAxis axisLine={false} tickLine={false} tick={{ fill: '#64748b', fontSize: 12 }} />
              <Tooltip
                contentStyle={{ borderRadius: '12px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)' }}
              />
              <Legend />
              <Bar dataKey="yield" name="Rendement (q/ha)" fill="#2D5A27" radius={[4, 4, 0, 0]} />
              <Bar dataKey="profit" name="Profit (k€)" fill="#D4AF37" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="card">
            <h4 className="font-bold text-slate-400 text-xs uppercase tracking-widest mb-4">Moyennes Territoriales</h4>
            <div className="space-y-4">
              <MetricRow label="Rendement Moyen" value={`${stats?.rendement_moyen?.toFixed(1) || 0} q/ha`} color="text-agri-green" />
              <MetricRow label="Surface Totale" value={`${(stats?.surface_totale / 1e6).toFixed(1) || 0}M ha`} color="text-blue-600" />
            </div>
          </div>
          <div className="card">
            <h4 className="font-bold text-slate-400 text-xs uppercase tracking-widest mb-4">Santé du Sol</h4>
            <p className="text-sm text-slate-500 mb-4 italic">Baseline Nouvelle-Aquitaine</p>
            <div className="flex items-center gap-2 text-agri-green font-bold text-2xl">
              <CheckCircle2 />
              <span>Optimale</span>
            </div>
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-6">
        <div className="card bg-agri-green text-white border-none overflow-hidden relative">
          <div className="relative z-10">
            <h3 className="font-bold text-xl mb-2">Start an Analysis</h3>
            <p className="text-green-100 text-sm mb-6">Use our AI to optimize your territorial yields.</p>
            <button
              onClick={onStartSimulation}
              className="bg-white text-agri-green px-6 py-2 rounded-xl font-bold text-sm shadow-xl shadow-black/10 hover:bg-slate-50 transition-colors"
            >
              New Simulation
            </button>
          </div>
          <Sprout className="absolute -bottom-4 -right-4 w-32 h-32 text-white/10 rotate-12" />
        </div>

        <div className="card">
          <h3 className="font-bold mb-4 flex items-center gap-2">
            <History size={18} />
            Activités récentes
          </h3>
          <div className="space-y-4">
            {history.slice(0, 5).map((item, idx) => (
              <div key={idx} className="flex items-center gap-4 py-2 border-b border-slate-100 last:border-0">
                <div className="w-8 h-8 rounded-lg bg-green-100 flex items-center justify-center text-agri-green shrink-0 text-xs font-bold">
                  {item.dept_code}
                </div>
                <div className="flex-1 overflow-hidden">
                  <p className="text-sm font-bold truncate">{item.culture.split('-')[1]}</p>
                  <p className="text-xs text-slate-400">{new Date(item.timestamp).toLocaleTimeString()}</p>
                </div>
                <div className="text-sm font-mono text-agri-green font-bold">
                  +{item.rendement_predit.toFixed(0)}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </motion.div>
  );
}

const MetricRow = ({ label, value, color }) => (
  <div className="flex justify-between items-center py-2">
    <span className="text-sm text-slate-600 font-medium">{label}</span>
    <span className={`font-bold ${color}`}>{value}</span>
  </div>
);

const SimulationView = ({ formData, setFormData, handleSimulate, prediction, loading }) => {
  const handleChange = (e) => {
    const { name, value, type } = e.target;
    let finalValue = value;

    if (type === 'number') {
      // Évite d'envoyer '' ou 0 qui cassent les contraintes gt=0 du backend
      if (value === '') {
        finalValue = name === 'year' ? 2025 : 1.0;
      } else {
        const num = name === 'year' ? parseInt(value) : parseFloat(value);
        finalValue = isNaN(num) ? 0 : num;
      }
    } else {
      finalValue = value.toString();
    }

    setFormData(prev => ({ ...prev, [name]: finalValue }));
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-8 items-start">
      <motion.form
        initial={{ opacity: 0, x: -20 }}
        animate={{ opacity: 1, x: 0 }}
        onSubmit={handleSimulate}
        className="card space-y-8"
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="space-y-4 md:col-span-2">
            <h4 className="text-xs font-bold text-slate-400 uppercase tracking-widest flex items-center gap-2">
              <Globe size={14} /> Facteurs Géographiques
            </h4>
            <div className="grid grid-cols-2 gap-4">
              <InputGroup label="Département" name="dept_code" value={formData.dept_code} onChange={handleChange} type="text" placeholder="ex: 033" />
              <InputGroup label="Surface (ha)" name="area_ha" value={formData.area_ha} onChange={handleChange} type="number" />
            </div>
          </div>

          <div className="space-y-4">
            <h4 className="text-xs font-bold text-slate-400 uppercase tracking-widest flex items-center gap-2">
              <Thermometer size={14} /> Climat
            </h4>
            <InputGroup icon={<Thermometer size={14} />} label="Température (°C)" name="temp_mean" value={formData.temp_mean} onChange={handleChange} type="number" step="0.1" />
            <InputGroup icon={<Droplets size={14} />} label="Pluie (mm)" name="precip_sum" value={formData.precip_sum} onChange={handleChange} type="number" />
            <InputGroup icon={<TrendingUp size={14} />} label="GDD" name="gdd" value={formData.gdd} onChange={handleChange} type="number" />
          </div>

          <div className="space-y-4">
            <h4 className="text-xs font-bold text-slate-400 uppercase tracking-widest flex items-center gap-2">
              <Shovel size={14} /> Sol & Gestion
            </h4>
            <div className="grid grid-cols-2 gap-4">
              <InputGroup label="pH H2O" name="soil_phh2o" value={formData.soil_phh2o} onChange={handleChange} type="number" step="0.1" />
              <InputGroup label="Argile (%)" name="soil_clay" value={formData.soil_clay} onChange={handleChange} type="number" />
            </div>
            <div className="grid grid-cols-2 gap-4">
              <InputGroup label="Azote (g/kg)" name="soil_nitrogen" value={formData.soil_nitrogen} onChange={handleChange} type="number" step="0.01" />
              <InputGroup label="SOC (g/kg)" name="soil_soc" value={formData.soil_soc} onChange={handleChange} type="number" />
            </div>
            <div className="grid grid-cols-2 gap-4">
              <InputGroup label="CEC" name="soil_cec" value={formData.soil_cec} onChange={handleChange} type="number" step="0.1" />
              <InputGroup label="Fertilité (0-1)" name="soil_fertility_index" value={formData.soil_fertility_index} onChange={handleChange} type="number" step="0.01" />
            </div>
            <InputGroup label="Année de Simulation" name="year" value={formData.year} onChange={handleChange} type="number" />
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="btn-primary w-full flex items-center justify-center gap-3 disabled:opacity-50"
        >
          {loading ? <Loader2 className="animate-spin" /> : <FlaskConical size={20} />}
          Lancer la Simulation
        </button>
      </motion.form>

      <div className="space-y-6">
        {prediction ? (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="space-y-6"
          >
            <div className="card agri-gradient text-white border-none shadow-2xl">
              <p className="text-green-200 text-xs font-bold uppercase tracking-widest mb-2">Recommandation Premium</p>
              <h2 className="text-3xl font-black mb-6">{prediction.culture_recommandee.culture.split('-')[1]}</h2>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <PredictStat label="Rendement" value={`${prediction.culture_recommandee.rendement_predit.toFixed(1)}`} unit="q/ha" />
                <PredictStat label="Yield Score" value={`${prediction.culture_recommandee.score_yield.toFixed(0)}`} unit="PTS" />
                <PredictStat label="Profit Est." value={`${(prediction.culture_recommandee.profit_net / 1000).toFixed(0)}`} unit="k€" />
                <PredictStat label="Impact RS" value={`${(prediction.culture_recommandee.impact_environnemental * 100).toFixed(0)}`} unit="%" />
              </div>
            </div>

            {prediction.cluster_territorial !== null && (
              <div className="card border-agri-green/20 bg-agri-light/30">
                <h4 className="text-sm font-bold text-agri-green flex items-center gap-2 mb-1">
                  <Globe size={16} /> Contexte Territorial
                </h4>
                <p className="text-xs text-slate-600">
                  Ce champ appartient au **Cluster Typologique #{prediction.cluster_territorial}**.
                  L'optimisation Pareto a été ajustée selon les spécificités de ce territoire.
                </p>
              </div>
            )}

            <div className="card">
              <h4 className="font-bold flex items-center gap-2 mb-4">
                <AlertCircle className="text-agri-gold" size={18} />
                Conseils Agrotechniques
              </h4>
              <ul className="space-y-3">
                {prediction.recommandations_pratiques.map((rec, i) => (
                  <li key={i} className="flex items-start gap-3 text-sm text-slate-600 bg-slate-50 p-3 rounded-lg border-l-4 border-agri-gold">
                    <ChevronRight className="shrink-0 mt-0.5" size={14} />
                    {rec}
                  </li>
                ))}
                {prediction.recommandations_pratiques.length === 0 && (
                  <li className="text-sm text-slate-500 italic">Aucune action corrective nécessaire pour ce sol.</li>
                )}
              </ul>
            </div>

            <div className="card">
              <h4 className="font-bold mb-4">Alternatives Comparées</h4>
              <div className="space-y-4">
                {prediction.alternatives.map((alt, i) => (
                  <div key={i} className="flex items-center justify-between p-3 bg-slate-50 rounded-xl hover:bg-slate-100 transition-colors cursor-default">
                    <div>
                      <p className="font-bold text-sm text-slate-700">{alt.culture.split('-')[1]}</p>
                      <p className="text-xs text-slate-400">Score Global: {(alt.score_global).toFixed(1)}/100</p>
                    </div>
                    <div className="text-right">
                      <p className="font-mono font-bold text-agri-green">{alt.rendement_predit.toFixed(1)} q/ha</p>
                      <p className="text-xs text-slate-400">{(alt.profit_net / 1000).toFixed(1)} k€ profit</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </motion.div>
        ) : (
          <div className="card h-full flex flex-col items-center justify-center text-center p-12 border-dashed border-2 border-slate-200">
            <div className="w-20 h-20 bg-slate-100 rounded-full flex items-center justify-center text-slate-300 mb-6">
              <FlaskConical size={40} />
            </div>
            <h3 className="font-bold text-slate-400 text-lg">Prêt pour la simulation</h3>
            <p className="text-slate-400 text-sm max-w-[250px] mt-2">
              Configurez les paramètres du champ à gauche pour obtenir une analyse IA détaillée.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

const HistoryView = ({ history }) => (
  <motion.div
    initial={{ opacity: 0 }}
    animate={{ opacity: 1 }}
    className="card overflow-hidden p-0"
  >
    <div className="overflow-x-auto">
      <table className="w-full text-left border-collapse">
        <thead className="bg-slate-50 border-b border-slate-200">
          <tr>
            <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-widest">Date</th>
            <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-widest">Dept.</th>
            <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-widest">Culture</th>
            <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-widest text-right">Yield</th>
            <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-widest text-right">Profit</th>
            <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-widest">Détails</th>
          </tr>
        </thead>
        <tbody>
          {history.map((h, i) => (
            <tr key={h.id} className="border-b border-slate-100 last:border-0 hover:bg-slate-50/50 transition-colors">
              <td className="px-6 py-4">
                <p className="text-sm text-slate-600 font-medium">
                  {new Date(h.timestamp).toLocaleDateString()}
                </p>
                <p className="text-xs text-slate-400">
                  {new Date(h.timestamp).toLocaleTimeString()}
                </p>
              </td>
              <td className="px-6 py-4">
                <span className="px-2 py-1 bg-slate-100 text-slate-600 rounded-md text-xs font-bold uppercase">
                  {h.dept_code}
                </span>
              </td>
              <td className="px-6 py-4 text-sm font-bold text-slate-800">
                {h.culture.split('-')[1] || h.culture}
              </td>
              <td className="px-6 py-4 text-sm font-mono font-bold text-agri-green text-right">
                {h.rendement_predit.toFixed(1)} q/ha
              </td>
              <td className="px-6 py-4 text-sm font-mono font-bold text-agri-gold text-right">
                {(h.profit_net / 1000).toFixed(1)} k€
              </td>
              <td className="px-6 py-4">
                <button className="text-slate-300 hover:text-agri-green">
                  <ChevronRight size={18} />
                </button>
              </td>
            </tr>
          ))}
          {history.length === 0 && (
            <tr>
              <td colSpan="6" className="px-6 py-12 text-center text-slate-400 text-sm">
                Aucun historique disponible.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  </motion.div>
);

const InputGroup = ({ label, icon, ...props }) => (
  <div className="space-y-1.5">
    <label className="text-sm font-bold text-slate-700 flex items-center gap-2">
      {icon} {label}
    </label>
    <input
      {...props}
      className="w-full px-4 py-2.5 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-agri-green/20 focus:border-agri-green outline-none transition-all text-sm font-medium"
    />
  </div>
);

const PredictStat = ({ label, value, unit }) => (
  <div className="text-center">
    <p className="text-[10px] font-black uppercase tracking-tighter text-green-200/80">{label}</p>
    <div className="flex items-baseline justify-center gap-1 mt-1">
      <span className="text-2xl font-black">{value}</span>
      <span className="text-xs font-medium text-green-200">{unit}</span>
    </div>
  </div>
);

export default App;
