// Dream Air Eye Tracking -> VRCFaceTracking.
// Receives finished eye values from the Dream Air Eye Tracking app over UDP (127.0.0.1:8890)
// and hands them to VRCFT: gaze, eyelids, wide, squint, pupils, eyebrows.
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

    public override (bool SupportsEye, bool SupportsExpression) Supported => (true, false);

    public override (bool eyeSuccess, bool expressionSuccess) Initialize(bool eyeAvailable, bool expressionAvailable)
    {
        ModuleInformation.Name = "Dream Air Eye Tracking";
        if (!eyeAvailable)
            return (false, false);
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
        return (true, false);
    }

    void Receive()
    {
        var any = new IPEndPoint(IPAddress.Any, 0);
        while (_running)
        {
            try
            {
                var data = _udp.Receive(ref any);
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
        try { _udp?.Close(); } catch { }
        _thread?.Join(1000);
    }
}
