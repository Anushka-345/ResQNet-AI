import 'dotenv/config';
import express from 'express';
import rateLimit from 'express-rate-limit';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { z } from 'zod';
import { GoogleGenAI } from '@google/genai';
import {
  hashPassword,
  requireAuth,
  requireRole,
  signJwt,
  toPublicUser,
  verifyPassword,
  type AuthenticatedRequest,
} from './server/auth';
import { getDb, getStoreInfo, saveDb } from './server/store';
import { fetchStationWeather } from './server/weather';
import {
  classifyRiskLevel,
  computeAreaKm2,
  computeBBox,
  computeCentroid,
  findContainingZone,
  findNearestShelter,
  validateGeoJsonInput,
} from './src/lib/geoEngine';
import {
  buildActionRecommendations,
  computeDriftReport,
  engineerFeatures,
  explainPrediction,
  generateSyntheticFloodDataset,
  predictFromArtifact,
  scoreAnomaly,
  trainFloodModelSuite,
} from './src/lib/mlPipeline';
import { optimizeResourceAllocation } from './src/lib/optimizer';
import {
  buildExtractiveRagResponse,
  retrieveGuidanceCitations,
  VERIFIED_DISASTER_DOCUMENTS,
} from './src/lib/ragKnowledge';
import type {
  DisasterAlert,
  FloodFeatures,
  FloodZoneRecord,
  PredictionRecord,
  RagResponse,
  UnetPipelineStatus,
  UserRole,
} from './src/lib/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT ?? 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

// Optional server-side Gemini client (only invoked if GEMINI_API_KEY is configured)
const geminiClient =
  process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'
    ? new GoogleGenAI({
        apiKey: process.env.GEMINI_API_KEY,
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      })
    : null;

function getUnetStatus(): UnetPipelineStatus {
  const weightsPath = process.env.UNET_WEIGHTS_PATH?.trim() || null;
  const resolved = weightsPath ? path.resolve(weightsPath) : null;
  const weightsLoaded = Boolean(resolved && fs.existsSync(resolved));
  return {
    architecture: '2D U-Net (4-level encoder/decoder with skip connections)',
    framework: 'PyTorch (python_ml/unet_model.py)',
    pythonSourceDir: 'python_ml/',
    weightsLoaded,
    weightsPath: weightsLoaded ? weightsPath : null,
    operationalStatus: weightsLoaded ? 'ready' : 'requires_trained_weights',
    supportedMetrics: ['IoU (Jaccard Index)', 'Dice Score (F1)', 'Binary Cross-Entropy + Dice Loss'],
    inputChannels: ['SAR Backscatter (VV/VH)', 'DEM Elevation', 'Optical NDWI (optional)'],
    notes: weightsLoaded
      ? 'Checkpoint detected at configured UNET_WEIGHTS_PATH. Run python_ml/infer_unet.py for raster inference.'
      : 'No trained PyTorch checkpoint (.pt) is loaded. Operational flood-extent segmentation requires labeled SAR/optical raster masks and training via python_ml/train_unet.py. No fake pretrained weights are included.',
  };
}

function getActiveModelEntry() {
  const db = getDb();
  return db.mlBundle.models.find((m) => m.summary.isActive) ?? db.mlBundle.models[0];
}

// ---- Zod Schemas ----
const loginSchema = z.object({
  email: z.string().email().max(180),
  password: z.string().min(1).max(200),
});

const registerSchema = z.object({
  name: z.string().min(2).max(100),
  email: z.string().email().max(180),
  password: z.string().min(8).max(200),
});

const setupAdminSchema = z.object({
  name: z.string().min(2).max(100),
  email: z.string().email().max(180),
  password: z.string().min(8).max(200),
});

const createUserSchema = z.object({
  name: z.string().min(2).max(100),
  email: z.string().email().max(180),
  password: z.string().min(8).max(200),
  role: z.enum(['admin', 'analyst', 'viewer']),
});

const updateRoleSchema = z.object({
  role: z.enum(['admin', 'analyst', 'viewer']),
});

const floodFeaturesSchema = z.object({
  rainfallIntensityMmHr: z.number().finite().min(0).max(300),
  riverWaterLevelM: z.number().finite().min(0).max(40),
  historicalFloodEvents: z.number().finite().int().min(0).max(50),
  elevationM: z.number().finite().min(-20).max(4000),
  slopeDeg: z.number().finite().min(0).max(60),
  soilSaturationPct: z.number().finite().min(0).max(100),
  drainageCapacityIdx: z.number().finite().min(0.01).max(1),
  latitude: z.number().finite().min(-90).max(90),
  longitude: z.number().finite().min(-180).max(180),
  zoneId: z.string().max(120).optional(),
  zoneName: z.string().max(160).optional(),
});

const trainSchema = z.object({
  source: z.enum(['synthetic_development', 'user_uploaded']).default('synthetic_development'),
  sampleCount: z.number().int().min(80).max(1200).optional(),
  seed: z.number().int().min(1).max(9999999).optional(),
  datasetLabel: z.string().min(2).max(120).optional(),
  rows: z.array(z.record(z.string(), z.unknown())).max(2000).optional(),
});

const alertCreateSchema = z.object({
  severity: z.enum(['low', 'moderate', 'high', 'critical']),
  title: z.string().min(3).max(140),
  zoneId: z.string().max(120).optional(),
  zoneName: z.string().min(2).max(140),
  message: z.string().min(6).max(600),
});

const inventorySchema = z.object({
  rescueTeamsTotal: z.number().int().min(0).max(500),
  shelterCapacityTotal: z.number().int().min(0).max(200000),
  medicalKitsTotal: z.number().int().min(0).max(100000),
  boatsTotal: z.number().int().min(0).max(500),
});

const spatialQuerySchema = z.object({
  latitude: z.number().finite().min(-90).max(90),
  longitude: z.number().finite().min(-180).max(180),
});

const ragAskSchema = z.object({
  query: z.string().min(3).max(500),
});

// ---- Express App ----
async function startServer() {
  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '2mb' }));

  // Basic security headers
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  const authLimiter = rateLimit({
    windowMs: 15 * 60 * 1000,
    max: 60,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: 'Too many authentication attempts. Please wait and try again.' },
  });

  const computeLimiter = rateLimit({
    windowMs: 60 * 1000,
    max: 90,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: 'Rate limit exceeded. Slow down requests briefly.' },
  });

  // Boot DB eagerly so seed data and ML bundle are ready
  getDb();

  // Optional env-configured admin account check
  const envAdminPass = process.env.RESQNET_ADMIN_PASSWORD?.trim() || '';
  const hasEnvAdminPass = envAdminPass.length >= 8;

  // ---- Public Health ----
  app.get('/api/health', (_req, res) => {
    const db = getDb();
    const active = getActiveModelEntry();
    const store = getStoreInfo();
    res.json({
      status: 'ok',
      service: 'ResQNet AI',
      timestamp: new Date().toISOString(),
      storage: store,
      activeModel: {
        id: active.summary.id,
        name: active.summary.displayName,
        version: active.summary.version,
        dataSource: active.summary.dataSource,
      },
      zonesCount: db.zones.length,
      predictionsCount: db.predictions.length,
      weatherMode: process.env.WEATHER_LIVE_ENABLED === 'false' ? 'mock_development' : 'open_meteo_with_fallback',
      unetOperationalStatus: getUnetStatus().operationalStatus,
      mlflowConfigured: Boolean(process.env.MLFLOW_TRACKING_URI),
    });
  });

  // ---- Auth Endpoints ----
  app.get('/api/auth/status', (_req, res) => {
    const db = getDb();
    const hasAdmin = db.users.some((u) => u.role === 'admin') || hasEnvAdminPass;
    res.json({
      needsAdminSetup: !hasAdmin,
      envAdminConfigured: hasEnvAdminPass,
      userCount: db.users.length,
    });
  });

  app.post('/api/auth/setup-admin', authLimiter, (req, res) => {
    const db = getDb();
    const hasAdmin = db.users.some((u) => u.role === 'admin');
    if (hasAdmin || hasEnvAdminPass) {
      res.status(409).json({ error: 'Administrator account is already configured.' });
      return;
    }
    const parsed = setupAdminSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid setup details.', details: parsed.error.flatten() });
      return;
    }
    const { name, email, password } = parsed.data;
    const normEmail = email.toLowerCase().trim();
    const { hash, salt } = hashPassword(password);
    const now = new Date().toISOString();
    const adminUser = {
      id: `usr-${Date.now()}`,
      email: normEmail,
      name: name.trim(),
      role: 'admin' as UserRole,
      passwordHash: hash,
      passwordSalt: salt,
      createdAt: now,
      lastLoginAt: now,
    };
    db.users.push(adminUser);
    saveDb(db);
    const publicUser = toPublicUser(adminUser);
    const token = signJwt(publicUser);
    res.status(201).json({ token, user: publicUser });
  });

  app.post('/api/auth/register', authLimiter, (req, res) => {
    const db = getDb();
    const parsed = registerSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid registration details.', details: parsed.error.flatten() });
      return;
    }
    const normEmail = parsed.data.email.toLowerCase().trim();
    if (db.users.some((u) => u.email === normEmail)) {
      res.status(409).json({ error: 'An account with this email already exists.' });
      return;
    }
    const { hash, salt } = hashPassword(parsed.data.password);
    const now = new Date().toISOString();
    const user = {
      id: `usr-${Date.now()}`,
      email: normEmail,
      name: parsed.data.name.trim(),
      role: 'viewer' as UserRole, // Least-privilege default
      passwordHash: hash,
      passwordSalt: salt,
      createdAt: now,
      lastLoginAt: now,
    };
    db.users.push(user);
    saveDb(db);
    const publicUser = toPublicUser(user);
    res.status(201).json({ token: signJwt(publicUser), user: publicUser });
  });

  app.post('/api/auth/login', authLimiter, (req, res) => {
    const db = getDb();
    const parsed = loginSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Provide a valid email and password.' });
      return;
    }
    const normEmail = parsed.data.email.toLowerCase().trim();

    // Check env-configured admin passcode override first
    if (hasEnvAdminPass && normEmail === 'admin@resqnet.local' && parsed.data.password === envAdminPass) {
      const envAdmin = {
        id: 'usr-env-admin',
        email: 'admin@resqnet.local',
        name: 'System Administrator',
        role: 'admin' as UserRole,
        createdAt: db.createdAt,
        lastLoginAt: new Date().toISOString(),
      };
      res.json({ token: signJwt(envAdmin), user: envAdmin });
      return;
    }

    const user = db.users.find((u) => u.email === normEmail);
    if (!user || !verifyPassword(parsed.data.password, user.passwordHash, user.passwordSalt)) {
      res.status(401).json({ error: 'Invalid email or password.' });
      return;
    }
    user.lastLoginAt = new Date().toISOString();
    saveDb(db);
    const publicUser = toPublicUser(user);
    res.json({ token: signJwt(publicUser), user: publicUser });
  });

  app.get('/api/auth/me', requireAuth, (req: AuthenticatedRequest, res) => {
    const db = getDb();
    const found = db.users.find((u) => u.id === req.user!.sub);
    if (found) {
      res.json({ user: toPublicUser(found) });
      return;
    }
    res.json({
      user: {
        id: req.user!.sub,
        email: req.user!.email,
        name: req.user!.name,
        role: req.user!.role,
        createdAt: db.createdAt,
      },
    });
  });

  // ---- User Management (Admin only) ----
  app.get('/api/users', requireAuth, requireRole('admin'), (_req, res) => {
    const db = getDb();
    res.json({ users: db.users.map(toPublicUser) });
  });

  app.post('/api/users', requireAuth, requireRole('admin'), (req, res) => {
    const db = getDb();
    const parsed = createUserSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid user payload.', details: parsed.error.flatten() });
      return;
    }
    const normEmail = parsed.data.email.toLowerCase().trim();
    if (db.users.some((u) => u.email === normEmail)) {
      res.status(409).json({ error: 'Email is already registered.' });
      return;
    }
    const { hash, salt } = hashPassword(parsed.data.password);
    const user = {
      id: `usr-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      email: normEmail,
      name: parsed.data.name.trim(),
      role: parsed.data.role,
      passwordHash: hash,
      passwordSalt: salt,
      createdAt: new Date().toISOString(),
    };
    db.users.push(user);
    saveDb(db);
    res.status(201).json({ user: toPublicUser(user) });
  });

  app.patch('/api/users/:id/role', requireAuth, requireRole('admin'), (req: AuthenticatedRequest, res) => {
    const db = getDb();
    const parsed = updateRoleSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid role.' });
      return;
    }
    const target = db.users.find((u) => u.id === req.params.id);
    if (!target) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    if (target.id === req.user!.sub && parsed.data.role !== 'admin') {
      res.status(400).json({ error: 'Cannot downgrade your own active administrator account.' });
      return;
    }
    target.role = parsed.data.role;
    saveDb(db);
    res.json({ user: toPublicUser(target) });
  });

  app.delete('/api/users/:id', requireAuth, requireRole('admin'), (req: AuthenticatedRequest, res) => {
    const db = getDb();
    if (req.params.id === req.user!.sub) {
      res.status(400).json({ error: 'Cannot delete your own active account.' });
      return;
    }
    const before = db.users.length;
    db.users = db.users.filter((u) => u.id !== req.params.id);
    if (db.users.length === before) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    saveDb(db);
    res.json({ deleted: true });
  });

  // ---- Dashboard Summary ----
  app.get('/api/dashboard/summary', requireAuth, (_req, res) => {
    const db = getDb();
    const active = getActiveModelEntry();
    const highRiskZones = db.zones.filter((z) => z.properties.riskLevel === 'critical' || z.properties.riskLevel === 'high');
    const totalPopExposed = highRiskZones.reduce((s, z) => s + z.properties.populationExposed, 0);
    const activeAlerts = db.alerts.filter((a) => !a.acknowledged);
    const recentPredictions = db.predictions.slice(0, 6);
    const anomalyCount = db.predictions.filter((p) => p.isAnomaly).length;
    const plan = optimizeResourceAllocation(db.zones, db.inventory, db.shelters);

    res.json({
      kpis: {
        highRiskZonesCount: highRiskZones.length,
        totalZonesCount: db.zones.length,
        populationAtRisk: totalPopExposed,
        unacknowledgedAlerts: activeAlerts.length,
        predictionsLogged: db.predictions.length,
        anomaliesFlagged: anomalyCount,
        weightedCoveragePct: plan.totals.weightedCoveragePct,
      },
      activeModel: active.summary,
      topRiskZones: [...db.zones].sort((a, b) => b.properties.riskScore - a.properties.riskScore).slice(0, 5),
      activeAlerts: activeAlerts.slice(0, 4),
      recentPredictions,
      storage: getStoreInfo(),
      unetStatus: getUnetStatus(),
      dataNotices: {
        mlDataset: active.summary.dataSource === 'synthetic_development'
          ? 'Synthetic development dataset (do not treat metrics as real-world operational accuracy)'
          : 'User-uploaded dataset',
        geospatial: 'Seed watershed polygons are illustrative development zones unless replaced via GeoJSON ingestion.',
        weather: db.weatherCache.some((w) => w.isLive)
          ? 'Live Open-Meteo feeds active for reporting stations.'
          : 'Using development mock weather fallback until live fetch runs.',
      },
    });
  });

  // ---- Zones & Geospatial Intelligence ----
  app.get('/api/zones', requireAuth, (_req, res) => {
    const db = getDb();
    res.json({ zones: db.zones, shelters: db.shelters, stations: db.stations });
  });

  app.post('/api/zones/ingest', requireAuth, requireRole('analyst'), computeLimiter, (req, res) => {
    const db = getDb();
    const validation = validateGeoJsonInput(req.body?.geojson ?? req.body);
    if (!validation.valid) {
      res.status(400).json({ error: 'GeoJSON validation failed.', details: validation.errors });
      return;
    }

    const active = getActiveModelEntry();
    const ingested: FloodZoneRecord[] = [];
    const now = new Date().toISOString();

    for (let i = 0; i < validation.features.length; i++) {
      const f = validation.features[i];
      const props = f.properties;
      const numOr = (val: unknown, fallback: number, min: number, max: number) => {
        const n = Number(val);
        return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
      };
      const centroid = computeCentroid(f.geometry);
      const features: FloodFeatures = {
        rainfallIntensityMmHr: numOr(props.rainfallIntensityMmHr ?? props.rainfall, 42, 0, 300),
        riverWaterLevelM: numOr(props.riverWaterLevelM ?? props.waterLevel, 5.4, 0, 40),
        historicalFloodEvents: Math.round(numOr(props.historicalFloodEvents, 3, 0, 50)),
        elevationM: numOr(props.elevationM ?? props.elevation, 15, -20, 4000),
        slopeDeg: numOr(props.slopeDeg ?? props.slope, 2.2, 0, 60),
        soilSaturationPct: numOr(props.soilSaturationPct, 65, 0, 100),
        drainageCapacityIdx: numOr(props.drainageCapacityIdx, 0.48, 0.01, 1),
        latitude: centroid[0],
        longitude: centroid[1],
      };

      const predictedRisk = Number(predictFromArtifact(active.artifact, features).toFixed(3));
      const zone: FloodZoneRecord = {
        id: `zone-ing-${Date.now()}-${i}`,
        geometry: f.geometry,
        properties: {
          name: (f.name || `Ingested Zone ${db.zones.length + i + 1}`).slice(0, 120),
          basin: (f.basin || 'Custom Watershed').slice(0, 100),
          riskLevel: classifyRiskLevel(predictedRisk),
          riskScore: predictedRisk,
          populationExposed: Math.round(numOr(props.populationExposed ?? props.population, 12500, 0, 5000000)),
          elevationM: features.elevationM,
          slopeDeg: features.slopeDeg,
          soilSaturationPct: features.soilSaturationPct,
          drainageCapacityIdx: features.drainageCapacityIdx,
          historicalFloodEvents: features.historicalFloodEvents,
          rainfallIntensityMmHr: features.rainfallIntensityMmHr,
          riverWaterLevelM: features.riverWaterLevelM,
          accessibilityIdx: numOr(props.accessibilityIdx, 0.65, 0.05, 1),
          dataSource: 'user_ingested',
          updatedAt: now,
        },
        centroid,
        areaKm2: computeAreaKm2(f.geometry),
        bbox: computeBBox(f.geometry),
      };
      db.zones.push(zone);
      ingested.push(zone);
    }

    saveDb(db);
    res.status(201).json({ ingestedCount: ingested.length, zones: ingested });
  });

  app.delete('/api/zones/:id', requireAuth, requireRole('admin'), (req, res) => {
    const db = getDb();
    const before = db.zones.length;
    db.zones = db.zones.filter((z) => z.id !== req.params.id);
    if (db.zones.length === before) {
      res.status(404).json({ error: 'Zone not found.' });
      return;
    }
    saveDb(db);
    res.json({ deleted: true });
  });

  app.post('/api/zones/spatial-query', requireAuth, (req, res) => {
    const db = getDb();
    const parsed = spatialQuerySchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Valid latitude and longitude are required.' });
      return;
    }
    const { latitude, longitude } = parsed.data;
    const zone = findContainingZone(latitude, longitude, db.zones);
    const nearestShelter = db.shelters.length > 0 ? findNearestShelter(latitude, longitude, db.shelters) : null;
    res.json({
      query: { latitude, longitude },
      insideZone: Boolean(zone),
      zone,
      nearestShelter,
      spatialBackend: getStoreInfo().postgisConfigured ? 'postgis_configured_fallback_active' : 'in_app_raycast_engine',
    });
  });

  app.get('/api/stations', requireAuth, (_req, res) => {
    const db = getDb();
    res.json({ stations: db.stations });
  });

  // ---- Weather Data Integration ----
  app.get('/api/weather', requireAuth, async (req, res) => {
    const db = getDb();
    const forceRefresh = req.query.refresh === '1';
    const cacheAgeMs = db.weatherCachedAt ? Date.now() - new Date(db.weatherCachedAt).getTime() : Infinity;

    if (!forceRefresh && db.weatherCache.length > 0 && cacheAgeMs < 10 * 60 * 1000) {
      const liveCount = db.weatherCache.filter((w) => w.isLive).length;
      res.json({
        readings: db.weatherCache,
        liveCount,
        fallbackCount: db.weatherCache.length - liveCount,
        fetchedAt: db.weatherCachedAt,
        fromCache: true,
      });
      return;
    }

    const result = await fetchStationWeather(db.stations);
    db.weatherCache = result.readings;
    db.weatherCachedAt = result.fetchedAt;
    // Update station rainfall readouts honestly with provider tag
    for (const r of result.readings) {
      const st = db.stations.find((s) => s.id === r.stationId);
      if (st) {
        st.rainfallMmHr = r.precipitationMmHr;
        st.dataSource = r.isLive ? 'live_open_meteo' : 'mock_development';
        st.updatedAt = result.fetchedAt;
      }
    }
    saveDb(db);
    res.json({ ...result, fromCache: false });
  });

  // ---- Disaster Alerts ----
  app.get('/api/alerts', requireAuth, (_req, res) => {
    const db = getDb();
    res.json({ alerts: [...db.alerts].sort((a, b) => b.issuedAt.localeCompare(a.issuedAt)) });
  });

  app.post('/api/alerts', requireAuth, requireRole('analyst'), (req, res) => {
    const db = getDb();
    const parsed = alertCreateSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid alert payload.', details: parsed.error.flatten() });
      return;
    }
    const alert: DisasterAlert = {
      id: `alt-${Date.now()}`,
      severity: parsed.data.severity,
      title: parsed.data.title,
      zoneId: parsed.data.zoneId,
      zoneName: parsed.data.zoneName,
      source: 'operator_issued',
      message: parsed.data.message,
      issuedAt: new Date().toISOString(),
      acknowledged: false,
    };
    db.alerts.unshift(alert);
    saveDb(db);
    res.status(201).json({ alert });
  });

  app.patch('/api/alerts/:id/acknowledge', requireAuth, requireRole('analyst'), (req: AuthenticatedRequest, res) => {
    const db = getDb();
    const alert = db.alerts.find((a) => a.id === req.params.id);
    if (!alert) {
      res.status(404).json({ error: 'Alert not found.' });
      return;
    }
    alert.acknowledged = true;
    alert.acknowledgedBy = req.user!.email;
    saveDb(db);
    res.json({ alert });
  });

  // ---- ML Pipeline, Monitoring & Drift ----
  app.get('/api/ml/models', requireAuth, (_req, res) => {
    const db = getDb();
    res.json({
      models: db.mlBundle.models.map((m) => m.summary),
      edaSummary: db.mlBundle.edaSummary,
      isolationForest: {
        trees: db.mlBundle.isolationForest.trees.length,
        sampleSize: db.mlBundle.isolationForest.sampleSize,
        anomalyThreshold: db.mlBundle.isolationForest.anomalyThreshold,
      },
      mlflowTrackingUriConfigured: Boolean(process.env.MLFLOW_TRACKING_URI),
    });
  });

  app.post('/api/ml/train', requireAuth, requireRole('admin'), computeLimiter, (req, res) => {
    const db = getDb();
    const parsed = trainSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid training request.', details: parsed.error.flatten() });
      return;
    }

    try {
      let rows;
      let label;
      if (parsed.data.source === 'user_uploaded') {
        if (!parsed.data.rows || parsed.data.rows.length < 40) {
          res.status(400).json({
            error: 'Provide at least 40 labeled JSON rows (including floodOccurred: 0 or 1) for custom training.',
          });
          return;
        }
        rows = parsed.data.rows.map((r, i) => ({
          id: `usr-row-${i + 1}`,
          rainfallIntensityMmHr: Number(r.rainfallIntensityMmHr),
          riverWaterLevelM: Number(r.riverWaterLevelM),
          historicalFloodEvents: Number(r.historicalFloodEvents),
          elevationM: Number(r.elevationM),
          slopeDeg: Number(r.slopeDeg),
          soilSaturationPct: Number(r.soilSaturationPct),
          drainageCapacityIdx: Number(r.drainageCapacityIdx),
          latitude: Number(r.latitude ?? 29.74),
          longitude: Number(r.longitude ?? -95.37),
          floodOccurred: (Number(r.floodOccurred) === 1 ? 1 : Number(r.floodOccurred) === 0 ? 0 : undefined) as 0 | 1,
          dataSource: 'user_uploaded' as const,
        }));
        label = parsed.data.datasetLabel || `Uploaded Dataset (n=${rows.length})`;
      } else {
        const count = parsed.data.sampleCount ?? 420;
        const seed = parsed.data.seed ?? Math.floor(Math.random() * 900000) + 1000;
        rows = generateSyntheticFloodDataset(count, seed);
        label = parsed.data.datasetLabel || `Synthetic Hydrological Dev Set (n=${count}, seed=${seed})`;
      }

      const bundle = trainFloodModelSuite(rows, label, parsed.data.source);
      db.mlBundle = bundle;

      const now = new Date().toISOString();
      for (const m of bundle.models) {
        db.experiments.unshift({
          id: `exp-${m.summary.modelType}-${Date.now()}-${Math.floor(Math.random() * 999)}`,
          runName: `${m.summary.displayName} (${m.summary.version})`,
          modelType: m.summary.modelType,
          dataSource: m.summary.dataSource,
          parameters: m.summary.hyperparameters,
          metrics: {
            precision: m.summary.metrics.precision,
            recall: m.summary.metrics.recall,
            f1Score: m.summary.metrics.f1Score,
            rocAuc: m.summary.metrics.rocAuc,
            logLoss: m.summary.metrics.logLoss,
            brierScore: m.summary.metrics.brierScore,
          },
          createdAt: now,
        });
      }
      db.experiments = db.experiments.slice(0, 60);
      saveDb(db);

      res.json({
        models: bundle.models.map((m) => m.summary),
        edaSummary: bundle.edaSummary,
        notice:
          parsed.data.source === 'synthetic_development'
            ? 'Models trained on synthetic development data. Do not present these metrics as real-world flood prediction accuracy.'
            : 'Models trained and serialized from uploaded dataset.',
      });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Training failed.' });
    }
  });

  app.post('/api/ml/models/:id/activate', requireAuth, requireRole('admin'), (req, res) => {
    const db = getDb();
    const exists = db.mlBundle.models.some((m) => m.summary.id === req.params.id);
    if (!exists) {
      res.status(404).json({ error: 'Model ID not found.' });
      return;
    }
    for (const m of db.mlBundle.models) {
      m.summary.isActive = m.summary.id === req.params.id;
    }
    saveDb(db);
    res.json({ activeModel: getActiveModelEntry().summary });
  });

  app.get('/api/ml/drift', requireAuth, (_req, res) => {
    const db = getDb();
    const recentFeatures = db.predictions.slice(0, 100).map((p) => p.features);
    res.json(computeDriftReport(db.mlBundle, recentFeatures));
  });

  app.get('/api/ml/experiments', requireAuth, (_req, res) => {
    const db = getDb();
    res.json({
      experiments: db.experiments,
      mlflowTrackingUriConfigured: Boolean(process.env.MLFLOW_TRACKING_URI),
    });
  });

  app.get('/api/ml/unet-status', requireAuth, (_req, res) => {
    res.json(getUnetStatus());
  });

  // ---- Predictions & History ----
  app.post('/api/predictions', requireAuth, requireRole('analyst'), computeLimiter, (req: AuthenticatedRequest, res) => {
    const db = getDb();
    const parsed = floodFeaturesSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid hydrological feature input.', details: parsed.error.flatten() });
      return;
    }

    const { zoneId, zoneName, ...features } = parsed.data;
    const active = getActiveModelEntry();
    const probability = Number(predictFromArtifact(active.artifact, features).toFixed(4));
    const riskLevel = classifyRiskLevel(probability);

    // Compute scaled vector for Isolation Forest anomaly check
    const eng = engineerFeatures(features);
    const baseline = db.mlBundle.trainBaseline;
    const scaledApprox = [
      (eng.rainfallIntensityMmHr - baseline.featureMeans.rainfallIntensityMmHr) / baseline.featureStds.rainfallIntensityMmHr,
      (eng.riverWaterLevelM - baseline.featureMeans.riverWaterLevelM) / baseline.featureStds.riverWaterLevelM,
      (eng.historicalFloodEvents - baseline.featureMeans.historicalFloodEvents) / baseline.featureStds.historicalFloodEvents,
      (eng.elevationM - baseline.featureMeans.elevationM) / baseline.featureStds.elevationM,
      (eng.slopeDeg - baseline.featureMeans.slopeDeg) / baseline.featureStds.slopeDeg,
      (eng.soilSaturationPct - baseline.featureMeans.soilSaturationPct) / baseline.featureStds.soilSaturationPct,
      (eng.drainageCapacityIdx - baseline.featureMeans.drainageCapacityIdx) / baseline.featureStds.drainageCapacityIdx,
      0,
      0,
      0,
      0,
    ];
    const { anomalyScore, isAnomaly } = scoreAnomaly(db.mlBundle.isolationForest, scaledApprox);
    const contributions = explainPrediction(active.artifact, features, baseline.featureMeans);
    const matchedZone = zoneId
      ? db.zones.find((z) => z.id === zoneId)
      : findContainingZone(features.latitude, features.longitude, db.zones);

    const record: PredictionRecord = {
      id: `pred-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      timestamp: new Date().toISOString(),
      userId: req.user!.sub,
      userEmail: req.user!.email,
      zoneId: matchedZone?.id ?? zoneId,
      zoneName: matchedZone?.properties.name ?? zoneName,
      modelId: active.summary.id,
      modelType: active.summary.modelType,
      modelVersion: active.summary.version,
      dataSource: active.summary.dataSource,
      features,
      floodProbability: probability,
      riskLevel,
      anomalyScore,
      isAnomaly,
      confidenceNote: `Raw model probability (test Brier=${active.summary.metrics.brierScore.toFixed(3)}). Not externally calibrated against live flood observations.`,
      explanationDisclaimer:
        'Perturbation-based model-sensitivity attribution relative to training mean; reflects statistical correlation in the fitted model, not causal evidence.',
      contributions,
      recommendedActions: buildActionRecommendations(probability, features, isAnomaly),
    };

    db.predictions.unshift(record);
    db.predictions = db.predictions.slice(0, 500);

    // Update zone risk score if matched and create alert if critical
    if (matchedZone) {
      matchedZone.properties.riskScore = probability;
      matchedZone.properties.riskLevel = riskLevel;
      matchedZone.properties.rainfallIntensityMmHr = features.rainfallIntensityMmHr;
      matchedZone.properties.riverWaterLevelM = features.riverWaterLevelM;
      matchedZone.properties.updatedAt = record.timestamp;
    }

    if (riskLevel === 'critical') {
      db.alerts.unshift({
        id: `alt-pred-${Date.now()}`,
        severity: 'critical',
        title: `Critical model risk forecast${matchedZone ? `: ${matchedZone.properties.name}` : ''}`,
        zoneId: matchedZone?.id,
        zoneName: matchedZone?.properties.name ?? `${features.latitude.toFixed(3)}, ${features.longitude.toFixed(3)}`,
        source: 'model_threshold',
        message: `Forecast flood probability ${(probability * 100).toFixed(1)}% (${active.summary.displayName}). Verify sensor gauges before issuing public orders.`,
        issuedAt: record.timestamp,
        acknowledged: false,
      });
      db.alerts = db.alerts.slice(0, 100);
    }

    saveDb(db);
    res.status(201).json({ prediction: record });
  });

  app.post('/api/predictions/generate-batch', requireAuth, requireRole('analyst'), computeLimiter, (req: AuthenticatedRequest, res) => {
    const db = getDb();
    const active = getActiveModelEntry();
    const baseline = db.mlBundle.trainBaseline;
    const now = new Date().toISOString();
    const created: PredictionRecord[] = [];

    for (let i = 0; i < db.zones.length; i++) {
      const z = db.zones[i];
      const features: FloodFeatures = {
        rainfallIntensityMmHr: z.properties.rainfallIntensityMmHr,
        riverWaterLevelM: z.properties.riverWaterLevelM,
        historicalFloodEvents: z.properties.historicalFloodEvents,
        elevationM: z.properties.elevationM,
        slopeDeg: z.properties.slopeDeg,
        soilSaturationPct: z.properties.soilSaturationPct,
        drainageCapacityIdx: z.properties.drainageCapacityIdx,
        latitude: z.centroid[0],
        longitude: z.centroid[1],
      };

      const probability = Number(predictFromArtifact(active.artifact, features).toFixed(4));
      const riskLevel = classifyRiskLevel(probability);
      const eng = engineerFeatures(features);
      const scaledApprox = [
        (eng.rainfallIntensityMmHr - baseline.featureMeans.rainfallIntensityMmHr) / baseline.featureStds.rainfallIntensityMmHr,
        (eng.riverWaterLevelM - baseline.featureMeans.riverWaterLevelM) / baseline.featureStds.riverWaterLevelM,
        (eng.historicalFloodEvents - baseline.featureMeans.historicalFloodEvents) / baseline.featureStds.historicalFloodEvents,
        (eng.elevationM - baseline.featureMeans.elevationM) / baseline.featureStds.elevationM,
        (eng.slopeDeg - baseline.featureMeans.slopeDeg) / baseline.featureStds.slopeDeg,
        (eng.soilSaturationPct - baseline.featureMeans.soilSaturationPct) / baseline.featureStds.soilSaturationPct,
        (eng.drainageCapacityIdx - baseline.featureMeans.drainageCapacityIdx) / baseline.featureStds.drainageCapacityIdx,
        0,
        0,
        0,
        0,
      ];
      const { anomalyScore, isAnomaly } = scoreAnomaly(db.mlBundle.isolationForest, scaledApprox);
      const contributions = explainPrediction(active.artifact, features, baseline.featureMeans);

      const record: PredictionRecord = {
        id: `pred-batch-${Date.now()}-${i}`,
        timestamp: now,
        userId: req.user!.sub,
        userEmail: req.user!.email,
        zoneId: z.id,
        zoneName: z.properties.name,
        modelId: active.summary.id,
        modelType: active.summary.modelType,
        modelVersion: active.summary.version,
        dataSource: active.summary.dataSource,
        features,
        floodProbability: probability,
        riskLevel,
        anomalyScore,
        isAnomaly,
        confidenceNote: `Raw model probability (test Brier=${active.summary.metrics.brierScore.toFixed(3)}). Not externally calibrated against live flood observations.`,
        explanationDisclaimer:
          'Perturbation-based model-sensitivity attribution relative to training mean; reflects statistical correlation in the fitted model, not causal evidence.',
        contributions,
        recommendedActions: buildActionRecommendations(probability, features, isAnomaly),
      };

      z.properties.riskScore = probability;
      z.properties.riskLevel = riskLevel;
      z.properties.updatedAt = now;
      created.push(record);
    }

    db.predictions = [...created, ...db.predictions].slice(0, 500);
    saveDb(db);
    res.status(201).json({ generatedCount: created.length, predictions: created });
  });

  app.get('/api/predictions', requireAuth, (_req, res) => {
    const db = getDb();
    res.json({ predictions: db.predictions });
  });

  app.delete('/api/predictions/:id', requireAuth, requireRole('admin'), (req, res) => {
    const db = getDb();
    const before = db.predictions.length;
    db.predictions = db.predictions.filter((p) => p.id !== req.params.id);
    if (db.predictions.length === before) {
      res.status(404).json({ error: 'Prediction record not found.' });
      return;
    }
    saveDb(db);
    res.json({ deleted: true });
  });

  // ---- Resource Allocation & Optimization ----
  app.get('/api/resources', requireAuth, (_req, res) => {
    const db = getDb();
    const plan = optimizeResourceAllocation(db.zones, db.inventory, db.shelters);
    res.json({ inventory: db.inventory, shelters: db.shelters, plan });
  });

  app.put('/api/resources/inventory', requireAuth, requireRole('admin'), (req, res) => {
    const db = getDb();
    const parsed = inventorySchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid inventory values.', details: parsed.error.flatten() });
      return;
    }
    db.inventory = { ...parsed.data, updatedAt: new Date().toISOString() };
    saveDb(db);
    const plan = optimizeResourceAllocation(db.zones, db.inventory, db.shelters);
    res.json({ inventory: db.inventory, plan });
  });

  app.post('/api/resources/optimize', requireAuth, requireRole('analyst'), (req, res) => {
    const db = getDb();
    const override = inventorySchema.safeParse(req.body);
    const inv = override.success
      ? { ...override.data, updatedAt: new Date().toISOString() }
      : db.inventory;
    const plan = optimizeResourceAllocation(db.zones, inv, db.shelters);
    res.json({ plan });
  });

  // ---- Verified RAG Knowledge Assistant ----
  app.get('/api/rag/documents', requireAuth, (_req, res) => {
    res.json({ documents: VERIFIED_DISASTER_DOCUMENTS });
  });

  app.post('/api/rag/ask', requireAuth, computeLimiter, async (req, res) => {
    const parsed = ragAskSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Please enter a concise question (3–500 characters).' });
      return;
    }
    const { query } = parsed.data;
    const citations = retrieveGuidanceCitations(query, 3);
    const emergencyNotice =
      'Informational guidance only — not an official emergency alert. Follow local emergency management orders and active NWS/civil defense warnings first.';

    if (geminiClient && citations.length > 0) {
      try {
        const contextBlock = citations
          .map((c, idx) => `[${idx + 1}] ${c.title} (${c.agency})\n${c.excerpt}`)
          .join('\n\n');
        const interaction = await geminiClient.interactions.create({
          model: 'gemini-helium',
          system_instruction:
            'You are a careful flood-preparedness reference assistant. Answer strictly using the provided verified passages. Cite sources inline as [1], [2], [3]. Keep answers concise, factual, and calm. Do not invent facts or issue official emergency alerts.',
          input: `Verified sources:\n${contextBlock}\n\nQuestion: ${query}`,
          store: false,
        });
        const synthesized = interaction.output_text?.trim();
        if (synthesized) {
          const response: RagResponse = {
            query,
            classification: 'informational_guidance',
            emergencyNotice,
            answer: synthesized,
            synthesisMode: 'gemini_grounded',
            citations,
            generatedAt: new Date().toISOString(),
          };
          res.json(response);
          return;
        }
      } catch (err) {
        console.warn('Gemini RAG synthesis unavailable, falling back to extractive citations:', err instanceof Error ? err.message : err);
      }
    }

    res.json(buildExtractiveRagResponse(query));
  });

  // ---- Fallback 404 for unknown API routes ----
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  // ---- Vite dev middleware or production static files ----
  if (!IS_PROD) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ResQNet AI server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start ResQNet AI server:', err);
  process.exit(1);
});
