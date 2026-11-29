// Dream Air Eye Tracking -> VRCFaceTracking.
// Receives finished eye values from the Dream Air Eye Tracking app over UDP (127.0.0.1:8890)
// and hands them to VRCFT: gaze, eyelids, wide, squint, pupils, eyebrows.
// It also receives Baballonia's mouth tracking (OSC on 127.0.0.1:8888, the same data the Babble
// module uses), so this one module does eyes + mouth and nothing fights over the eyes.
using System.Net;
using System.Net.Sockets;
using Microsoft.Extensions.Logging;
using VRCFaceTracking;
using VRCFaceTracking.Core.Params.Expressions;
using VRCFaceTracking.Core.Types;

namespace DreamAirModule;

public class DreamAirEyeModule : ExtTrackingModule
{
    const int Port = 8890;
    const int NFloats = 16;
    UdpClient _udp;
    Thread _thread;
    volatile bool _running;
    readonly object _lock = new();
    readonly float[] _v = new float[NFloats];
    DateTime _last = DateTime.MinValue;

    const int MouthPort = 8888;
    UdpClient _mouthUdp;
    Thread _mouthThread;
    readonly Dictionary<UnifiedExpressions, float> _mouth = new();
    DateTime _mouthLast = DateTime.MinValue;
    bool _mouthOn;
    // mouth calibration: each shape's resting value (your neutral face) is subtracted
    readonly Dictionary<UnifiedExpressions, float> _rest = new();
    readonly Dictionary<UnifiedExpressions, (double sum, int n)> _capture = new();
    DateTime _captureUntil = DateTime.MinValue;
    DateTime _lastSave = DateTime.MinValue;
    string RestFile => Path.Combine(Path.GetDirectoryName(GetType().Assembly.Location) ?? ".", "DreamAirMouthNeutral.json");

    public override (bool SupportsEye, bool SupportsExpression) Supported => (true, true);

    public override (bool eyeSuccess, bool expressionSuccess) Initialize(bool eyeAvailable, bool expressionAvailable)
    {
        ModuleInformation.Name = "Dream Air Eye Tracking";
        if (expressionAvailable)
        {
            try
            {
                _mouthUdp = new UdpClient(new IPEndPoint(IPAddress.Loopback, MouthPort));
                _mouthUdp.Client.ReceiveTimeout = 500;
                _mouthOn = true;
            }
            catch (Exception e)
            {
                Logger.LogWarning("Dream Air: mouth port {Port} busy ({Msg}); mouth not handled here", MouthPort, e.Message);
            }
        }
        if (!eyeAvailable)
        {
            if (_mouthOn) { StartMouth(); return (false, true); }
            return (false, false);
        }
        try
        {
            _udp = new UdpClient(new IPEndPoint(IPAddress.Loopback, Port));
            _udp.Client.ReceiveTimeout = 500;
        }
        catch (Exception e)
        {
            Logger.LogError("Dream Air: can't listen on port {Port}: {Msg}", Port, e.Message);
            return (false, false);
        }
        _v[4] = _v[5] = 1f; // eyes open until data arrives
        _running = true;
        _thread = new Thread(Receive) { IsBackground = true, Name = "DreamAirReceive" };
        _thread.Start();
        Logger.LogInformation("Dream Air: listening on 127.0.0.1:{Port}", Port);
        if (_mouthOn) StartMouth();
        return (true, _mouthOn);
    }

    // ------------------------------------------------------------------ mouth (Baballonia OSC)
    static readonly Dictionary<string, UnifiedExpressions[]> Special = new(StringComparer.OrdinalIgnoreCase)
    {
        ["mouthFunnel"] = new[] { UnifiedExpressions.LipFunnelUpperLeft, UnifiedExpressions.LipFunnelUpperRight,
                                  UnifiedExpressions.LipFunnelLowerLeft, UnifiedExpressions.LipFunnelLowerRight },
        ["mouthPucker"] = new[] { UnifiedExpressions.LipPuckerUpperLeft, UnifiedExpressions.LipPuckerUpperRight,
                                  UnifiedExpressions.LipPuckerLowerLeft, UnifiedExpressions.LipPuckerLowerRight },
        ["mouthRollUpper"] = new[] { UnifiedExpressions.LipSuckUpperLeft, UnifiedExpressions.LipSuckUpperRight },
        ["mouthRollLower"] = new[] { UnifiedExpressions.LipSuckLowerLeft, UnifiedExpressions.LipSuckLowerRight },
        ["mouthLeft"] = new[] { UnifiedExpressions.MouthUpperLeft, UnifiedExpressions.MouthLowerLeft },
        ["mouthRight"] = new[] { UnifiedExpressions.MouthUpperRight, UnifiedExpressions.MouthLowerRight },
        ["mouthShrugUpper"] = new[] { UnifiedExpressions.MouthRaiserUpper },
        ["mouthShrugLower"] = new[] { UnifiedExpressions.MouthRaiserLower },
        ["mouthClose"] = new[] { UnifiedExpressions.MouthClosed },
        ["mouthSmileLeft"] = new[] { UnifiedExpressions.MouthCornerPullLeft, UnifiedExpressions.MouthCornerSlantLeft },
        ["mouthSmileRight"] = new[] { UnifiedExpressions.MouthCornerPullRight, UnifiedExpressions.MouthCornerSlantRight },
    };

    void LoadRest()
    {
        try
        {
            if (!File.Exists(RestFile)) return;
            foreach (var line in File.ReadAllLines(RestFile))
            {
                var parts = line.Split('=');
                if (parts.Length == 2 && Enum.TryParse(parts[0], out UnifiedExpressions ex) &&
                    float.TryParse(parts[1], System.Globalization.NumberStyles.Float,
                                   System.Globalization.CultureInfo.InvariantCulture, out float v))
                    _rest[ex] = v;
            }
            Logger.LogInformation("Dream Air: loaded mouth neutral ({Count} shapes)", _rest.Count);
        }
        catch (Exception e) { Logger.LogWarning("Dream Air: couldn't read mouth neutral: {Msg}", e.Message); }
    }

    void SaveRest()
    {
        try
        {
            var lines = _rest.Select(kv => kv.Key + "=" + kv.Value.ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture));
            File.WriteAllLines(RestFile, lines);
        }
        catch { }
    }

    // Called for every new mouth value. Learns the resting value slowly (falls fast, rises very slowly),
    // or exactly during a "neutral face" capture from the app.
    float Calibrate(UnifiedExpressions ex, float v)
    {
        if (DateTime.UtcNow < _captureUntil)
        {
            _capture.TryGetValue(ex, out var c);
            _capture[ex] = (c.sum + v, c.n + 1);
        }
        if (!_rest.TryGetValue(ex, out float rest)) rest = 0f;
        if (v < rest) rest += (v - rest) * 0.02f;
        else rest += (v - rest) * 0.00005f;
        rest = Math.Clamp(rest, 0f, 0.35f);
        _rest[ex] = rest;
        return Math.Clamp((v - rest) / (1f - rest), 0f, 1f);
    }

    void FinishCapture()
    {
        foreach (var kv in _capture)
            if (kv.Value.n > 0) _rest[kv.Key] = Math.Clamp((float)(kv.Value.sum / kv.Value.n), 0f, 0.35f);
        Logger.LogInformation("Dream Air: mouth neutral captured ({Count} shapes)", _capture.Count);
        _capture.Clear();
        SaveRest();
    }

    void StartMouth()
    {
        LoadRest();
        _mouthThread = new Thread(ReceiveMouth) { IsBackground = true, Name = "DreamAirMouth" };
        _mouthThread.Start();
        Logger.LogInformation("Dream Air: mouth from Baballonia on 127.0.0.1:{Port}", MouthPort);
    }

    void ReceiveMouth()
    {
        var any = new IPEndPoint(IPAddress.Any, 0);
        while (_running || _mouthOn)
        {
            try { HandleOsc(_mouthUdp.Receive(ref any), 0); }
            catch (SocketException) { }
            catch (ObjectDisposedException) { break; }
            catch (Exception) { }
        }
    }

    static int Pad(int n) => (n + 4) & ~3;

    static string ReadStr(byte[] d, int start, int end, out int next)
    {
        int i = start;
        while (i < end && d[i] != 0) i++;
        next = start + Pad(i - start);
        return System.Text.Encoding.ASCII.GetString(d, start, i - start);
    }

    void HandleOsc(byte[] d, int depth)
    {
        if (d.Length < 8 || depth > 4) return;
        if (d[0] == '#')   // "#bundle" + timetag + (size, element)...
        {
            int i = 16;
            while (i + 4 <= d.Length)
            {
                int size = (d[i] << 24) | (d[i + 1] << 16) | (d[i + 2] << 8) | d[i + 3];
                i += 4;
                if (size <= 0 || i + size > d.Length) break;
                var el = new byte[size];
                Buffer.BlockCopy(d, i, el, 0, size);
                HandleOsc(el, depth + 1);
                i += size;
            }
            return;
        }
        string addr = ReadStr(d, 0, d.Length, out int p);
        if (p >= d.Length) return;
        string tags = ReadStr(d, p, d.Length, out p);
        if (tags.Length < 2 || tags[1] != 'f' || p + 4 > d.Length) return;
        float v = BitConverter.ToSingle(new[] { d[p + 3], d[p + 2], d[p + 1], d[p] }, 0);
        string name = addr.Substring(addr.LastIndexOf('/') + 1);
        if (name.Contains("Eye", StringComparison.OrdinalIgnoreCase)) return;  // eyes come from Dream Air
        UnifiedExpressions[] targets = null;
        if (!Special.TryGetValue(name, out targets) && name.Length > 0)
        {
            string pascal = char.ToUpperInvariant(name[0]) + name.Substring(1);
            if (Enum.TryParse(pascal, out UnifiedExpressions ex)) targets = new[] { ex };
        }
        if (targets == null) return;
        lock (_lock)
        {
            foreach (var t in targets) _mouth[t] = Calibrate(t, v);
            _mouthLast = DateTime.UtcNow;
        }
    }

    void Receive()
    {
        var any = new IPEndPoint(IPAddress.Any, 0);
        while (_running)
        {
            try
            {
                var data = _udp.Receive(ref any);
                // "DAMN": capture the mouth's neutral (resting) pose for the next 3 seconds
                if (data.Length >= 4 && data[0] == 'D' && data[1] == 'A' && data[2] == 'M' && data[3] == 'N')
                {
                    lock (_lock) { _capture.Clear(); _captureUntil = DateTime.UtcNow.AddSeconds(3); }
                    Logger.LogInformation("Dream Air: capturing mouth neutral...");
                    continue;
                }
                // "DAET", uint32 version, then float32 values (little endian)
                if (data.Length < 8 + 4 * NFloats || data[0] != 'D' || data[1] != 'A' || data[2] != 'E' || data[3] != 'T')
                    continue;
                lock (_lock)
                {
                    for (int i = 0; i < NFloats; i++)
                        _v[i] = BitConverter.ToSingle(data, 8 + 4 * i);
                    _last = DateTime.UtcNow;
                }
            }
            catch (SocketException) { }
            catch (ObjectDisposedException) { break; }
        }
    }

    public override void Update()
    {
        float[] v = new float[NFloats];
        bool fresh;
        lock (_lock)
        {
            Array.Copy(_v, v, NFloats);
            fresh = (DateTime.UtcNow - _last).TotalSeconds < 1.0;
        }
        if (_mouthOn)
        {
            lock (_lock)
            {
                if (_captureUntil != DateTime.MinValue && DateTime.UtcNow >= _captureUntil)
                {
                    _captureUntil = DateTime.MinValue;
                    FinishCapture();
                    _lastSave = DateTime.UtcNow;
                }
                else if ((DateTime.UtcNow - _lastSave).TotalMinutes > 2)
                {
                    _lastSave = DateTime.UtcNow;
                    SaveRest();
                }
                if ((DateTime.UtcNow - _mouthLast).TotalSeconds < 1.0)
                    foreach (var kv in _mouth)
                        UnifiedTracking.Data.Shapes[(int)kv.Key].Weight = kv.Value;
            }
        }
        if (fresh)
        {
            var eye = UnifiedTracking.Data.Eye;
            eye.Left.Gaze = new Vector2(v[0], v[1]);
            eye.Right.Gaze = new Vector2(v[2], v[3]);
            eye.Left.Openness = v[4];
            eye.Right.Openness = v[5];
            eye.Left.PupilDiameter_MM = 2f + 6f * v[10];
            eye.Right.PupilDiameter_MM = 2f + 6f * v[11];

            var s = UnifiedTracking.Data.Shapes;
            s[(int)UnifiedExpressions.EyeWideLeft].Weight = v[6];
            s[(int)UnifiedExpressions.EyeWideRight].Weight = v[7];
            s[(int)UnifiedExpressions.EyeSquintLeft].Weight = v[8];
            s[(int)UnifiedExpressions.EyeSquintRight].Weight = v[9];
            s[(int)UnifiedExpressions.BrowInnerUpLeft].Weight = v[12];
            s[(int)UnifiedExpressions.BrowOuterUpLeft].Weight = v[12];
            s[(int)UnifiedExpressions.BrowInnerUpRight].Weight = v[13];
            s[(int)UnifiedExpressions.BrowOuterUpRight].Weight = v[13];
            s[(int)UnifiedExpressions.BrowLowererLeft].Weight = v[14];
            s[(int)UnifiedExpressions.BrowPinchLeft].Weight = v[14];
            s[(int)UnifiedExpressions.BrowLowererRight].Weight = v[15];
            s[(int)UnifiedExpressions.BrowPinchRight].Weight = v[15];
        }
        Thread.Sleep(5);
    }

    public override void Teardown()
    {
        _running = false;
        _mouthOn = false;
        try { _udp?.Close(); } catch { }
        try { _mouthUdp?.Close(); } catch { }
        _thread?.Join(1000);
        _mouthThread?.Join(1000);
    }
}
