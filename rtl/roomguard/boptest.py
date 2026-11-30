"""BOPTEST REST adapter for an already provisioned emulator, not physical HVAC.

No endpoint or test instance is created automatically. Point mappings and units
must be validated against the selected case before sending an override.
"""
import json
import math
import urllib.parse
import urllib.request


class BoptestClient:
    def __init__(self, base_url, test_id=None, timeout=30):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ('http','https') or not parsed.netloc:
            raise ValueError('Expected an HTTP(S) BOPTEST base URL')
        self.base_url=base_url.rstrip('/')
        self.test_id=test_id
        self.timeout=timeout
        self.input_metadata=None
        self.validated_roots=set()

    def request(self, method, endpoint, payload=None):
        suffix='' if self.test_id is None else '/'+urllib.parse.quote(self.test_id,safe='')
        data=None if payload is None else json.dumps(payload,allow_nan=False).encode()
        req=urllib.request.Request(self.base_url+'/'+endpoint+suffix,data=data,
            headers={'Content-Type':'application/json'},method=method)
        with urllib.request.urlopen(req,timeout=self.timeout) as response:
            result=json.load(response)
        if result.get('status')!=200 or 'payload' not in result:
            raise RuntimeError('BOPTEST request failed: '+str(result.get('message','missing payload')))
        return result['payload']

    def validate_inputs(self, cooling_roots):
        metadata=self.request('GET','inputs')
        for root in cooling_roots:
            if root+'_u' not in metadata or root+'_activate' not in metadata:
                raise ValueError('Missing cooling override: '+root)
            if metadata[root+'_u'].get('Unit')!='K':
                raise ValueError('Only explicitly verified Kelvin setpoints are supported')
        self.input_metadata=metadata
        self.validated_roots=set(cooling_roots)

    def initialize(self,start_time,warmup_period=172800,step_seconds=300):
        if step_seconds<=0 or warmup_period<0:
            raise ValueError('Invalid simulation timing')
        self.request('PUT','step',{'step':step_seconds})
        return self.request('PUT','initialize',{'start_time':start_time,'warmup_period':warmup_period})

    def advance(self,cooling_roots,native_upper_c,offsets_c):
        if self.input_metadata is None:
            raise ValueError('Validate case input metadata before requesting control')
        if not len(cooling_roots)==len(native_upper_c)==len(offsets_c):
            raise ValueError('Zone mapping dimensions differ')
        payload={}
        for root,upper,offset in zip(cooling_roots,native_upper_c,offsets_c):
            if not math.isfinite(upper) or not math.isfinite(offset):
                raise ValueError('Non-finite setpoint')
            metadata=self.input_metadata.get(root+'_u')
            if metadata is None or root not in self.validated_roots:
                raise ValueError('Unvalidated input '+root)
            value=float(upper+offset+273.15)
            if offset:
                for limit,compare in [('Minimum',lambda x,y:x<y),('Maximum',lambda x,y:x>y)]:
                    if metadata.get(limit) is not None and compare(value,metadata[limit]):
                        raise ValueError('Setpoint outside declared emulator limits')
            # Release is explicit every step; never rely on a prior override expiring.
            payload[root+'_activate']=int(offset!=0)
            payload[root+'_u']=value
        return self.request('POST','advance',payload)

    def measurements(self):
        return self.request('GET','measurements')

    def kpis(self):
        return self.request('GET','kpi')
